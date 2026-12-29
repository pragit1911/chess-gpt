import argparse
from contextlib import nullcontext
from dataclasses import asdict
import math
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import config as cfg
from dataset import ITOS, STOI, get_batch
from model import ChessGPT, ChessGPTConfig


def resolve_device(requested=None):
    if requested:
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested, but no GPU is available.")
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_lr(step, max_iters, warmup_iters):
    if step < warmup_iters:
        return cfg.MAX_LR * (step + 1) / max(1, warmup_iters)
    if step >= max_iters:
        return cfg.MIN_LR
    decay_ratio = (step - warmup_iters) / max(1, max_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return cfg.MIN_LR + coeff * (cfg.MAX_LR - cfg.MIN_LR)


@torch.no_grad()
def estimate_loss(model, device, ctx, batch_size, eval_iters):
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(split, device, cfg.BLOCK_SIZE, batch_size)
            with ctx:
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def save_loss_plot(steps, train_losses, val_losses):
    cfg.OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = cfg.OUT_DIR / "loss_curve.png"
    plt.figure(figsize=(8, 4.5))
    plt.plot(steps, train_losses, label="Train", marker="o", linewidth=1.8)
    plt.plot(steps, val_losses, label="Val", marker="s", linewidth=1.8)
    plt.title("ChessGPT Pre-Training Loss")
    plt.xlabel("Step")
    plt.ylabel("Cross-Entropy Loss")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    return out_path


def train(max_iters=cfg.MAX_ITERS, batch_size=cfg.BATCH_SIZE, device=None, skip_plot=False):
    if not cfg.TRAIN_BIN.exists() or not cfg.VAL_BIN.exists():
        raise FileNotFoundError("Token shards missing. Run 'python dataset.py' first.")

    device = resolve_device(device)
    device_type = "cuda" if device.startswith("cuda") else "cpu"

    torch.manual_seed(cfg.SEED)
    if device_type == "cuda":
        torch.cuda.manual_seed(cfg.SEED)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        pt_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        ctx = torch.amp.autocast(device_type="cuda", dtype=pt_dtype)
        print(f"Using {torch.cuda.get_device_name(0)} ({pt_dtype})")
    else:
        pt_dtype = torch.float32
        ctx = nullcontext()
        print("Using CPU (float32)")

    model_cfg = ChessGPTConfig(**cfg.MODEL_CFG)
    model = ChessGPT(model_cfg).to(device)
    print(f"ChessGPT params: {model.num_params():,}")

    optimizer = model.configure_optimizers(
        weight_decay=cfg.WEIGHT_DECAY,
        lr=cfg.MAX_LR,
        betas=cfg.ADAM_BETAS,
        device=device,
    )
    scaler = torch.amp.GradScaler(
        device_type,
        enabled=(device_type == "cuda" and pt_dtype == torch.float16),
    )

    cfg.CKPT_DIR.mkdir(parents=True, exist_ok=True)
    warmup_iters = min(cfg.WARMUP_ITERS, max_iters)
    eval_interval = min(cfg.EVAL_INTERVAL, max(1, max_iters))

    steps, train_hist, val_hist = [], [], []
    best_val = float("inf")
    t0 = time.perf_counter()

    x, y = get_batch("train", device, cfg.BLOCK_SIZE, batch_size)

    for step in range(max_iters + 1):
        lr = get_lr(step, max_iters, warmup_iters)
        for group in optimizer.param_groups:
            group["lr"] = lr

        if step % eval_interval == 0 or step == max_iters:
            losses = estimate_loss(model, device, ctx, batch_size, cfg.EVAL_ITERS)
            elapsed = time.perf_counter() - t0
            steps.append(step)
            train_hist.append(losses["train"])
            val_hist.append(losses["val"])

            saved_note = ""
            if losses["val"] < best_val:
                best_val = losses["val"]
                # save config as a plain dict so checkpoints load cleanly with weights_only=True
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "model_cfg": asdict(model_cfg),
                        "iter_num": step,
                        "best_val_loss": best_val,
                        "stoi": STOI,
                        "itos": ITOS,
                    },
                    cfg.CKPT_PATH,
                )
                saved_note = " [saved]"

            print(
                f"step {step:4d}/{max_iters} | "
                f"train {losses['train']:.4f} | "
                f"val {losses['val']:.4f} | "
                f"lr {lr:.2e} | "
                f"{elapsed:5.1f}s{saved_note}"
            )

        if step == max_iters:
            break

        optimizer.zero_grad(set_to_none=True)
        for _ in range(cfg.GRAD_ACCUM_STEPS):
            with ctx:
                _, loss = model(x, y)
                loss = loss / cfg.GRAD_ACCUM_STEPS

            x, y = get_batch("train", device, cfg.BLOCK_SIZE, batch_size)
            scaler.scale(loss).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()

    mins = (time.perf_counter() - t0) / 60.0
    print(f"Finished in {mins:.2f} min | best val loss: {best_val:.4f} | ckpt: {cfg.CKPT_PATH}")

    if not skip_plot:
        plot_path = save_loss_plot(steps, train_hist, val_hist)
        print(f"Saved loss plot to {plot_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ChessGPT on tokenized PGN shards.")
    parser.add_argument("--max-iters", type=int, default=cfg.MAX_ITERS)
    parser.add_argument("--batch-size", type=int, default=cfg.BATCH_SIZE)
    parser.add_argument("--device", type=str, default=None, choices=["cpu", "cuda"])
    parser.add_argument("--skip-plot", action="store_true")
    args = parser.parse_args()
    train(
        max_iters=args.max_iters,
        batch_size=args.batch_size,
        device=args.device,
        skip_plot=args.skip_plot,
    )
