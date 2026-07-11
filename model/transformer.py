"""
VoraTransformer — LLaMA-style decoder-only transformer for Vora v0.1.

Architecture:
- RoPE (rotary position embeddings) — no learned/absolute position embeddings
- RMSNorm (pre-norm) — no LayerNorm
- SwiGLU feed-forward — no GELU MLP
- No bias anywhere (LLaMA convention)
- Weight tying between token embedding and LM head
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class VoraConfig:
    vocab_size: int          # NO default — read from the trained tokenizer (sp.get_piece_size()), never hardcode
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 324        # divisible by n_head (head_dim = 54); tuned to land near 10-13M total params
    ffn_hidden: int = 864    # SwiGLU intermediate dim, ~8/3 * n_embd rounded to a multiple of 32
    dropout: float = 0.1
    bias: bool = False       # no bias anywhere, LLaMA convention


class RMSNorm(nn.Module):
    """Root-mean-square layer norm: no mean subtraction, no bias, learned per-channel scale."""
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # Normalize by RMS, then apply learned scale
        norm_x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return norm_x * self.weight


def precompute_rope_cache(head_dim: int, block_size: int, base: float = 10000.0):
    """Precompute cos/sin cache for rotary position embeddings."""
    assert head_dim % 2 == 0, "head_dim must be even for RoPE"
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(block_size).float()
    freqs = torch.outer(t, inv_freq)  # (block_size, head_dim/2)
    emb = torch.cat((freqs, freqs), dim=-1)  # (block_size, head_dim)
    return emb.cos(), emb.sin()


def rotate_half(x):
    """Rotates half the hidden dims of the input, standard RoPE trick."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q, k, cos, sin):
    """
    Apply rotary position embeddings to q and k.
    q, k: (B, n_head, T, head_dim)
    cos, sin: (T, head_dim) -> broadcast to (1, 1, T, head_dim)
    """
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    q_rot = (q * cos) + (rotate_half(q) * sin)
    k_rot = (k * cos) + (rotate_half(k) * sin)
    return q_rot, k_rot


class CausalSelfAttention(nn.Module):
    def __init__(self, config: VoraConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0, \
            f"n_embd ({config.n_embd}) must be divisible by n_head ({config.n_head})"

        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.dropout = config.dropout

        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head

        # Fallback path only used if scaled_dot_product_attention is unavailable
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(config.block_size, config.block_size))
            .view(1, 1, config.block_size, config.block_size),
            persistent=False,
        )
        self.flash = hasattr(F, "scaled_dot_product_attention")

    def forward(self, x, rope_cos, rope_sin):
        B, T, C = x.size()

        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, nh, T, hd)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # Apply RoPE to q, k (not v)
        q, k = apply_rope(q, k, rope_cos[:T], rope_sin[:T])

        if self.flash:
            y = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=None,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,
            )
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
            att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))
        return y


class SwiGLU(nn.Module):
    def __init__(self, config: VoraConfig):
        super().__init__()
        self.gate = nn.Linear(config.n_embd, config.ffn_hidden, bias=config.bias)
        self.up = nn.Linear(config.n_embd, config.ffn_hidden, bias=config.bias)
        self.down = nn.Linear(config.ffn_hidden, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.down(F.silu(self.gate(x)) * self.up(x)))


class Block(nn.Module):
    def __init__(self, config: VoraConfig):
        super().__init__()
        self.ln_1 = RMSNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = RMSNorm(config.n_embd)
        self.mlp = SwiGLU(config)

    def forward(self, x, rope_cos, rope_sin):
        x = x + self.attn(self.ln_1(x), rope_cos, rope_sin)
        x = x + self.mlp(self.ln_2(x))
        return x


class VoraTransformer(nn.Module):
    def __init__(self, config: VoraConfig):
        super().__init__()
        self.config = config
        head_dim = config.n_embd // config.n_head

        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            drop=nn.Dropout(config.dropout),
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f=RMSNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying
        self.transformer.wte.weight = self.lm_head.weight

        # Precompute RoPE cos/sin cache, registered as buffers (not trained, not saved-required but harmless)
        rope_cos, rope_sin = precompute_rope_cache(head_dim, config.block_size)
        self.register_buffer("rope_cos", rope_cos, persistent=False)
        self.register_buffer("rope_sin", rope_sin, persistent=False)

        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith('down.weight') or pn.endswith('c_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        b, t = idx.size()
        assert t <= self.config.block_size, \
            f"Cannot forward sequence of length {t}, block size is {self.config.block_size}"

        tok_emb = self.transformer.wte(idx)  # (b, t, n_embd)
        x = self.transformer.drop(tok_emb)

        for block in self.transformer.h:
            x = block(x, self.rope_cos, self.rope_sin)

        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)

        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            return logits, loss
        return logits


def count_parameters(model):
    """Returns total trainable parameter count as an integer."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # NOTE: in the real repo, vocab_size must come from the trained tokenizer, e.g.:
    #   import sentencepiece as spm
    #   sp = spm.SentencePieceProcessor(model_file="tokenizer/vora_tokenizer.model")
    #   vocab_size = sp.get_piece_size()
    # Using 8000 here only as a placeholder for this standalone smoke test.
    config = VoraConfig(vocab_size=8000)
    model = VoraTransformer(config)

    params = count_parameters(model)
    print(f"Total parameters: {params / 1e6:.2f}M")

    dummy_input = torch.randint(0, config.vocab_size, (2, config.block_size))
    logits = model(dummy_input)
    print(f"Logits shape: {list(logits.shape)}")

    expected_shape = [2, config.block_size, config.vocab_size]
    if list(logits.shape) == expected_shape:
        print("Model architecture test passed")
    else:
        print(f"Model architecture test failed: expected {expected_shape}, got {list(logits.shape)}")

    # Also test with targets to confirm loss computation works
    dummy_targets = torch.randint(0, config.vocab_size, (2, config.block_size))
    logits, loss = model(dummy_input, dummy_targets)
    print(f"Loss: {loss.item():.4f}")
