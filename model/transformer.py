import torch
import torch.nn as nn
from torch.nn import functional as F
from dataclasses import dataclass

@dataclass
class VoraConfig:
    vocab_size: int   # NO default — must be passed in, read from the trained tokenizer's actual vocab size
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    ffn_hidden: int = 1024   # SwiGLU intermediate size, ~8/3 * n_embd rounded to nearest multiple of 32
    dropout: float = 0.1
    bias: bool = False       # LLaMA convention: no bias anywhere

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (LLaMA style)."""
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        variance = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(variance + self.eps) * self.weight

class SwiGLU(nn.Module):
    """SwiGLU feed-forward network (LLaMA style)."""
    def __init__(self, config):
        super().__init__()
        self.gate = nn.Linear(config.n_embd, config.ffn_hidden, bias=config.bias)
        self.up   = nn.Linear(config.n_embd, config.ffn_hidden, bias=config.bias)
        self.down = nn.Linear(config.ffn_hidden, config.n_embd, bias=config.bias)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))

def precompute_cos_sin(block_size, head_size, theta=10000.0):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_size, 2).float() / head_size))
    t = torch.arange(block_size).float()
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()

def rotate_half(x):
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_emb(x, cos, sin):
    return (x * cos) + (rotate_half(x) * sin)

class CausalSelfAttention(nn.Module):
    """Causal Self-Attention with RoPE (LLaMA style)."""
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout

        # Precompute RoPE cos and sin
        cos, sin = precompute_cos_sin(config.block_size, config.n_embd // config.n_head)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, x):
        B, T, C = x.size()

        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)

        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        # Slice and prepare cos/sin, matching device of x
        cos = self.cos[:T].to(x.device).unsqueeze(0).unsqueeze(1) # (1, 1, T, hs)
        sin = self.sin[:T].to(x.device).unsqueeze(0).unsqueeze(1) # (1, 1, T, hs)

        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)

        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True
        )

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))
        return y

class Block(nn.Module):
    """Transformer decoder block with RMSNorm and SwiGLU."""
    def __init__(self, config):
        super().__init__()
        self.ln_1 = RMSNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = RMSNorm(config.n_embd)
        self.mlp = SwiGLU(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

class VoraModel(nn.Module):
    """LLaMA-style autoregressive language model."""
    def __init__(self, config):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            drop = nn.Dropout(config.dropout),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = RMSNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying
        self.transformer.wte.weight = self.lm_head.weight

        # Init weights
        self.apply(self._init_weights)

        # Apply special scaled init to residual projections (similar to GPT-2/nanoGPT)
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight') or pn.endswith('down.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / (2 * config.n_layer) ** 0.5)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        b, t = idx.size()
        assert t <= self.config.block_size, f"Cannot forward sequence of length {t}, block size is {self.config.block_size}"

        x = self.transformer.wte(idx)
        x = self.transformer.drop(x)

        for block in self.transformer.h:
            x = block(x)

        x = self.transformer.ln_f(x)

        logits = self.lm_head(x)
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else:
            loss = None

        return logits, loss

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters())

# Alias VoraTransformer to VoraModel for flexibility/compatibility
VoraTransformer = VoraModel

if __name__ == "__main__":
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor()
    try:
        sp.load("tokenizer/vora_tokenizer.model")
        vocab_size = sp.get_piece_size()
    except Exception:
        vocab_size = 8000

    config = VoraConfig(vocab_size=vocab_size)
    model = VoraModel(config)
    print(f"Number of parameters: {model.count_parameters():,}")

    # Test forward pass with output shape test
    x = torch.randint(0, vocab_size, (2, 64))
    logits, loss = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape (logits): {logits.shape}")
    assert logits.shape == (2, 64, vocab_size), f"Expected shape (2, 64, {vocab_size}), got {logits.shape}"
    print("Output shape test passed!")

    # Test forward pass with targets for loss computation
    targets = torch.randint(0, vocab_size, (2, 64))
    logits_loss, loss = model(x, targets)
    print(f"Loss with targets: {loss.item() if loss is not None else 'None'}")
    assert loss is not None, "Loss should not be None when targets are provided"
    print("Loss calculation test passed!")
