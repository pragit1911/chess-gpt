# ChessGPT

Character-level decoder-only Transformer (~10.65M parameters) trained from scratch in PyTorch to play chess by predicting moves in Standard Algebraic Notation (PGN). It learns directly from move text without a search tree, evaluation function, or board-state encoder.

## Architecture and data

- **Dataset:** Streams up to 300,000 games (~70M tokens) from `gt1_8kElo_all_blocks.zip` in `adamkarvonen/chess_games` on Hugging Face, split 95/5 into memory-mapped `train.bin` and `val.bin` shards.
- **Tokenizer:** 32-character PGN alphabet covering digits, files `a-h`, piece letters (`B, K, N, Q, R`), castling (`O`), captures (`x`), notation symbols, spaces, and `\n` as the game delimiter.
- **Model:** 6 Transformer blocks, 6 attention heads, 384 embedding dimension, 256-character context window (~35-40 full moves), pre-LayerNorm residuals, tied token/output weights, and PyTorch SDPA FlashAttention.
- **Training defaults:** 2,000 steps, batch size 64 with 2 gradient accumulation steps (32,768 tokens/step), AdamW (`weight_decay=0.1` on 2D tensors), cosine decay from `6e-4` to `6e-5` with 150 warmup steps, and automatic `bfloat16`/`float16` mixed precision on CUDA.

## Files

- `config.py` - paths, vocabulary, model dimensions, and training/inference defaults
- `dataset.py` - downloads the zip archive, normalizes PGN strings, writes `uint16` shards, and serves memmap batches
- `model.py` - `ChessGPT` Transformer implementation
- `train.py` - training loop, periodic train/val evaluation, best-checkpoint saving, and loss plot export
- `engine.py` - loads checkpoints, samples moves with legal-move retries, and runs terminal play
- `app.py` - Gradio web UI with an SVG board, side selection, and temperature control
- `run.py` - wrapper script to run individual stages or the full pipeline

## Setup

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate
