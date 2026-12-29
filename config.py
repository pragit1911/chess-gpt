from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CKPT_DIR = ROOT / "checkpoints"
OUT_DIR = ROOT / "outputs"

HF_REPO = "adamkarvonen/chess_games"
ZIP_NAME = "gt1_8kElo_all_blocks.zip"

TRAIN_BIN = DATA_DIR / "train.bin"
VAL_BIN = DATA_DIR / "val.bin"
META_PATH = DATA_DIR / "meta.pkl"
CKPT_PATH = CKPT_DIR / "best_chess_gpt.pt"

# 32-char PGN alphabet; newline separates games
VOCAB = "".join(sorted("\n .-+#=0123456789BKNQROabcdefghx"))
VOCAB_SIZE = len(VOCAB)

MAX_GAMES = 300_000  # ~70M tokens, trains comfortably on one T4
VAL_EVERY = 20  # 1 in 20 games goes to val (5%)
FLUSH_SIZE = 10_000
MIN_PGN_LEN = 20

SEED = 1337
BLOCK_SIZE = 256
BATCH_SIZE = 64
GRAD_ACCUM_STEPS = 2

MODEL_CFG = {
    "block_size": BLOCK_SIZE,
    "vocab_size": VOCAB_SIZE,
    "n_layer": 6,
    "n_head": 6,
    "n_embd": 384,
    "dropout": 0.0,
    "bias": False,
}

MAX_ITERS = 2000
EVAL_INTERVAL = 200
EVAL_ITERS = 40
MAX_LR = 6e-4
MIN_LR = 6e-5
WARMUP_ITERS = 150
WEIGHT_DECAY = 0.1
ADAM_BETAS = (0.9, 0.95)
GRAD_CLIP = 1.0

TEMPERATURE = 0.1
MAX_MOVE_CHARS = 10
MAX_RETRIES = 5
