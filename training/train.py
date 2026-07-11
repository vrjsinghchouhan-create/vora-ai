import os
import sys
import time
import math
import json
import argparse
import contextlib
import torch
import torch.nn as nn
from torch.nn import functional as F
import sentencepiece as spm

# Ensure the root directory is on the python path
root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.append(root_dir)

from model.transformer import VoraConfig, VoraTransformer

def main():
    parser = argparse.ArgumentParser(description="Train VoraTransformer on Tiny Shakespeare")
    parser.add_argument("--tokenizer_path", type=str, default="tokenizer/vora_tokenizer.model", help="Path to the SentencePiece model")
    parser.add_argument("--dataset_path", type=str, default="data/raw/tinyshakespeare.txt", help="Path to raw dataset")
    parser.add_argument("--block_size", type=int, default=256, help="Sequence length (block_size)")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size (per micro-step)")
    parser.add_argument("--grad_accum_steps", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--max_steps", type=int, default=3000, help="Maximum number of training steps")
    parser.add_argument("--warmup_steps", type=int, default=150, help="Warmup steps")
    parser.add_argument("--learning_rate", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.1, help="Weight decay")
    parser.add_argument("--beta1", type=float, default=0.9, help="AdamW beta1")
    parser.add_argument("--beta2", type=float, default=0.95, help="AdamW beta2")
    parser.add_argument("--eval_interval", type=int, default=250, help="Evaluation interval in steps")
    parser.add_argument("--eval_batches", type=int, default=20, help="Number of batches to average over for evaluation")
    parser.add_argument("--checkpoints_dir", type=str, default="checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--logs_dir", type=str, default="training/logs", help="Directory to save logs")
    parser.add_argument("--prompt", type=str, default="First Citizen:", help="Prompt for sanity check generation")
    parser.add_argument("--n_layer", type=int, default=6, help="Number of transformer layers")
    parser.add_argument("--n_head", type=int, default=6, help="Number of attention heads")
    parser.add_argument("--n_embd", type=int, default=384, help="Embedding dimension")
    args = parser.parse_args()

    # Create directories if they do not exist
    os.makedirs(args.checkpoints_dir, exist_ok=True)
    os.makedirs(args.logs_dir, exist_ok=True)

    # 1. Setup tokenizer & config
    print(f"Loading SentencePiece tokenizer from {args.tokenizer_path}...")
    sp = spm.SentencePieceProcessor()
    if not os.path.exists(args.tokenizer_path):
        raise FileNotFoundError(f"Tokenizer model not found at {args.tokenizer_path}. Please train tokenizer first.")
    sp.load(args.tokenizer_path)
    vocab_size = sp.get_piece_size()
    print(f"Loaded tokenizer. Vocab size: {vocab_size}")

    # Set up config dynamically based on loaded tokenizer
    config = VoraConfig(
        vocab_size=vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
    )
    print(f"Model Configuration: {config}")

    # 2. Setup dataset
    print(f"Loading and encoding dataset from {args.dataset_path}...")
    if not os.path.exists(args.dataset_path):
        raise FileNotFoundError(f"Dataset not found at {args.dataset_path}. Please download dataset first.")

    with open(args.dataset_path, "r", encoding="utf-8") as f:
        text = f.read()

    # Encode fully into a single token id array
    ids = sp.encode(text)
    ids_tensor = torch.tensor(ids, dtype=torch.long)
    print(f"Encoded dataset. Total tokens: {len(ids_tensor):,}")

    # Split 90/10 contiguously into train/val
    split_idx = int(len(ids_tensor) * 0.9)
    train_data = ids_tensor[:split_idx]
    val_data = ids_tensor[split_idx:]
    print(f"Train tokens: {len(train_data):,}, Val tokens: {len(val_data):,}")

    # Simple get_batch function
    def get_batch(split):
        data = train_data if split == 'train' else val_data
        ix = torch.randint(len(data) - args.block_size, (args.batch_size,))
        x = torch.stack([data[i:i+args.block_size] for i in ix])
        y = torch.stack([data[i+1:i+1+args.block_size] for i in ix])
        return x, y

    # 3. Setup device & mixed precision
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    use_amp = False
    amp_dtype = torch.float32
    scaler = None

    if device == "cuda":
        if torch.cuda.is_bf16_supported():
            use_amp = True
            amp_dtype = torch.bfloat16
            print("Using CUDA with bf16 mixed precision")
        else:
            use_amp = True
            amp_dtype = torch.float16
            scaler = torch.cuda.amp.GradScaler()
            print("Using CUDA with fp16 mixed precision & GradScaler")
    else:
        print("Using CPU with fp32 precision")

    # Instantiate the model
    print("Instantiating VoraTransformer...")
    model = VoraTransformer(config).to(device)
    print(f"Number of parameters in model: {model.count_parameters():,}")

    # 4. Optimizer & learning rate schedule
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        betas=(args.beta1, args.beta2)
    )

    min_lr = args.learning_rate / 10.0

    def get_lr(step):
        if args.warmup_steps > 0 and step < args.warmup_steps:
            # linear warmup
            return args.learning_rate * (step + 1) / args.warmup_steps
        if step >= args.max_steps:
            return min_lr
        # Cosine decay down to min_lr
        denom = max(1, args.max_steps - args.warmup_steps)
        decay_ratio = (step - args.warmup_steps) / denom
        decay_ratio = max(0.0, min(1.0, decay_ratio))
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return min_lr + coeff * (args.learning_rate - min_lr)

    # 5. Helper function for evaluation
    ctx = torch.amp.autocast(device_type=device, dtype=amp_dtype) if use_amp else contextlib.nullcontext()

    @torch.no_grad()
    def estimate_loss():
        out = {}
        model.eval()
        for split in ['train', 'val']:
            losses = torch.zeros(args.eval_batches)
            for k in range(args.eval_batches):
                x, y = get_batch(split)
                x = x.to(device)
                y = y.to(device)
                with ctx:
                    _, loss = model(x, y)
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    # 6. Helper function for generation
    @torch.no_grad()
    def generate_sample(prompt_str, max_new_tokens=100, temperature=0.8):
        model.eval()
        # Encode prompt
        prompt_tokens = sp.encode(prompt_str)
        if len(prompt_tokens) == 0:
            prompt_tokens = [sp.bos_id() if sp.bos_id() != -1 else 0]

        idx = torch.tensor(prompt_tokens, dtype=torch.long, device=device).unsqueeze(0)

        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= config.block_size else idx[:, -config.block_size:]
            with ctx:
                logits, _ = model(idx_cond)
            logits = logits[:, -1, :]  # shape: (1, vocab_size)

            if temperature == 0.0:
                idx_next = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                probs = F.softmax(logits, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)

            idx = torch.cat((idx, idx_next), dim=1)

        decoded = sp.decode(idx[0].tolist())
        model.train()
        return decoded

    # 7. Training Loop Setup
    best_val_loss = float('inf')
    loss_history = []
    start_time = time.time()

    print(f"Starting training loop. Max steps: {args.max_steps}, Effective batch size: {args.batch_size * args.grad_accum_steps}")
    print(f"Logging intervals: evaluation every {args.eval_interval} steps.")

    model.train()
    for step in range(args.max_steps):
        # Determine and set learning rate
        lr = get_lr(step)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        step_start_time = time.time()
        train_loss_accum = 0.0

        # Accumulate gradients
        optimizer.zero_grad(set_to_none=True)
        for micro_step in range(args.grad_accum_steps):
            x, y = get_batch('train')
            x = x.to(device)
            y = y.to(device)

            with ctx:
                _, loss = model(x, y)
                loss_scaled = loss / args.grad_accum_steps

            if scaler is not None:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            train_loss_accum += loss.item()

        # Step optimizer
        if scaler is not None:
            scaler.unscale_(optimizer)

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        # Periodic Evaluation & Checkpointing
        if step == 0 or (step + 1) % args.eval_interval == 0 or (step + 1) == args.max_steps:
            # We also run on step 0 to confirm everything works, but we won't log or overwrite best unless it's a real step
            eval_losses = estimate_loss()
            train_eval_loss = eval_losses['train']
            val_eval_loss = eval_losses['val']

            print(f"Step {step + 1}/{args.max_steps} | Train Loss: {train_eval_loss:.4f} | Val Loss: {val_eval_loss:.4f} | LR: {lr:.2e}")

            # Log history (skip step 0 if desired, but good to keep)
            loss_history.append({
                "step": step + 1,
                "train_loss": train_eval_loss,
                "val_loss": val_eval_loss,
                "lr": lr
            })

            # Save periodic/latest checkpoint
            checkpoint = {
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'step': step + 1,
                'config': config
            }
            latest_ckpt_path = os.path.join(args.checkpoints_dir, "checkpoint.pt")
            torch.save(checkpoint, latest_ckpt_path)

            # Track best val loss and save best checkpoint separately
            if val_eval_loss < best_val_loss:
                best_val_loss = val_eval_loss
                best_ckpt_path = os.path.join(args.checkpoints_dir, "best.pt")
                torch.save(checkpoint, best_ckpt_path)
                print(f"New best validation loss achieved: {best_val_loss:.4f}. Saved best.pt.")

            # Save loss history to JSON
            log_file_path = os.path.join(args.logs_dir, "loss_history.json")
            with open(log_file_path, "w") as f:
                json.dump(loss_history, f, indent=4)

    total_time = time.time() - start_time
    print(f"\nTraining finished in {total_time:.2f} seconds.")
    print(f"Final Best Validation Loss: {best_val_loss:.4f}")

    # 8. Sanity check inference
    print("\nRunning post-training inference sanity check...")
    sample_text = generate_sample(args.prompt, max_new_tokens=100, temperature=0.8)
    print("=" * 60)
    print(f"Prompt: '{args.prompt}'")
    print(f"Generated text:\n{sample_text}")
    print("=" * 60)

if __name__ == "__main__":
    main()
