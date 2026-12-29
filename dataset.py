import argparse
import csv
import io
import itertools
import pickle
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from tqdm import tqdm

import config as cfg

STOI = {ch: i for i, ch in enumerate(cfg.VOCAB)}
ITOS = {i: ch for i, ch in enumerate(cfg.VOCAB)}
ALLOWED_CHARS = set(cfg.VOCAB) - {"\n"}

_DOT_SPACE_RE = re.compile(r"(\d+\.)\s*")
_MULTI_SPACE_RE = re.compile(r"\s+")
_RESULT_RE = re.compile(r"\s*(1-0|0-1|1/2-1/2|\*)\s*$")


def encode(text, stoi=STOI):
    return [stoi[c] for c in text if c in stoi]


def decode(ids, itos=ITOS):
    return "".join(itos[i] for i in ids)


def _ascii_lut():
    lut = np.zeros(256, dtype=np.uint16)
    for ch, idx in STOI.items():
        lut[ord(ch)] = idx
    return lut


def clean_pgn(raw):
    s = _RESULT_RE.sub("", raw.strip())
    s = _DOT_SPACE_RE.sub(r"\1 ", s)
    s = _MULTI_SPACE_RE.sub(" ", s).strip()
    s = "".join(c for c in s if c in ALLOWED_CHARS)
    return f"{s}\n" if s.startswith("1. ") else ""


def _find_pgn_col(row):
    openings = ("e4", "d4", "Nf3", "c4")
    for i, cell in enumerate(row):
        if "1." in cell and any(m in cell for m in openings):
            return i
    return len(row) - 1


def _flush(buf, fh, lut):
    if not buf:
        return 0
    raw = "".join(buf).encode("ascii")
    arr = lut[np.frombuffer(raw, dtype=np.uint8)]
    fh.write(arr.tobytes())
    buf.clear()
    return len(arr)


def download_archive():
    cfg.DATA_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = cfg.DATA_DIR / cfg.ZIP_NAME
    if zip_path.exists():
        return zip_path

    downloaded = hf_hub_download(
        repo_id=cfg.HF_REPO,
        filename=cfg.ZIP_NAME,
        repo_type="dataset",
        local_dir=str(cfg.DATA_DIR),
    )
    return Path(downloaded)


def build_dataset(max_games=cfg.MAX_GAMES):
    zip_path = download_archive()
    lut = _ascii_lut()

    with open(cfg.META_PATH, "wb") as f:
        pickle.dump({"vocab_size": cfg.VOCAB_SIZE, "stoi": STOI, "itos": ITOS}, f)

    # cap at 2^31 - 1 to avoid OverflowError on 64-bit Windows
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

    n_train = 0
    n_val = 0
    n_games = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
        if not csv_names:
            raise FileNotFoundError(f"No CSV found in {zip_path}: {zf.namelist()}")
        target_csv = csv_names[0]

        with zf.open(target_csv, "r") as raw_in, \
             open(cfg.TRAIN_BIN, "wb") as train_f, \
             open(cfg.VAL_BIN, "wb") as val_f:

            reader = csv.reader(io.TextIOWrapper(raw_in, encoding="utf-8", errors="ignore"))
            header = next(reader)
            first_row = next(reader)
            pgn_col = _find_pgn_col(first_row)
            print(f"Reading '{target_csv}' | PGN column #{pgn_col} ({header[pgn_col]})")

            train_buf = []
            val_buf = []
            rows = itertools.chain([first_row], reader)

            with tqdm(total=max_games, desc="Tokenizing games") as pbar:
                for row in rows:
                    if len(row) <= pgn_col:
                        continue
                    pgn = clean_pgn(row[pgn_col])
                    if len(pgn) < cfg.MIN_PGN_LEN:
                        continue

                    if n_games % cfg.VAL_EVERY == 0:
                        val_buf.append(pgn)
                    else:
                        train_buf.append(pgn)

                    n_games += 1
                    pbar.update(1)

                    if n_games % cfg.FLUSH_SIZE == 0:
                        n_train += _flush(train_buf, train_f, lut)
                        n_val += _flush(val_buf, val_f, lut)

                    if n_games >= max_games:
                        break

            n_train += _flush(train_buf, train_f, lut)
            n_val += _flush(val_buf, val_f, lut)

    train_mb = cfg.TRAIN_BIN.stat().st_size / (1024 ** 2)
    val_mb = cfg.VAL_BIN.stat().st_size / (1024 ** 2)
    print(f"Done: {n_games:,} games")
    print(f"train.bin: {n_train:,} tokens ({train_mb:.1f} MB)")
    print(f"val.bin:   {n_val:,} tokens ({val_mb:.1f} MB)")


def get_batch(split, device, block_size=cfg.BLOCK_SIZE, batch_size=cfg.BATCH_SIZE):
    path = cfg.TRAIN_BIN if split == "train" else cfg.VAL_BIN
    # reopen memmap per call so OS page cache doesn't grow during long runs
    data = np.memmap(path, dtype=np.uint16, mode="r")
    ix = torch.randint(len(data) - block_size, (batch_size,))

    x = torch.stack([torch.from_numpy(data[i : i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + block_size].astype(np.int64)) for i in ix])

    if str(device).startswith("cuda"):
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download and tokenize chess PGN games.")
    parser.add_argument("--max-games", type=int, default=cfg.MAX_GAMES)
    args = parser.parse_args()
    build_dataset(max_games=args.max_games)
