from pathlib import Path
import subprocess
import sys

import config as cfg

ROOT = Path(__file__).resolve().parent
SCRIPTS = {
    "data": "dataset.py",
    "train": "train.py",
    "play": "engine.py",
    "app": "app.py",
}


def run_step(step, extra_args=None):
    cmd = [sys.executable, str(ROOT / SCRIPTS[step])]
    if extra_args:
        cmd.extend(extra_args)
    subprocess.run(cmd, check=True)


def has_flag(args, flag):
    return any(a == flag or a.startswith(f"{flag}=") for a in args)


def require_shards():
    if not cfg.TRAIN_BIN.exists() or not cfg.VAL_BIN.exists():
        print("Token shards not found. Run 'python run.py data' first.")
        sys.exit(1)


def require_ckpt(extra_args):
    if not has_flag(extra_args, "--ckpt") and not cfg.CKPT_PATH.exists():
        print(f"Checkpoint not found at {cfg.CKPT_PATH}. Run 'python run.py train' first.")
        sys.exit(1)


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in (*SCRIPTS, "all"):
        print("Usage: python run.py [data|train|play|app|all] [script flags]")
        sys.exit(1)

    target = sys.argv[1]
    extra = sys.argv[2:]

    try:
        if target == "all":
            run_step("data")
            run_step("train", extra)
            run_step("app")
        elif target == "data":
            run_step("data", extra)
        elif target == "train":
            require_shards()
            run_step("train", extra)
        else:
            require_ckpt(extra)
            run_step(target, extra)
    except KeyboardInterrupt:
        sys.exit(0)
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)


if __name__ == "__main__":
    main()
