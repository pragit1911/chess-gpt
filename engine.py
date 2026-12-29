import argparse
from contextlib import nullcontext

import chess
import torch
from torch.nn import functional as F

import config as cfg
from model import ChessGPT, ChessGPTConfig


def format_pgn(moves):
    parts = []
    for i in range(0, len(moves), 2):
        num = i // 2 + 1
        if i + 1 < len(moves):
            parts.append(f"{num}. {moves[i]} {moves[i + 1]}")
        else:
            parts.append(f"{num}. {moves[i]}")

    # include the upcoming move number when White is to move
    if len(moves) % 2 == 0:
        parts.append(f"{len(moves) // 2 + 1}.")

    return "\n" + " ".join(parts) + " "


class ChessEngine:
    def __init__(self, ckpt_path=cfg.CKPT_PATH, device=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.device_type = "cuda" if str(device).startswith("cuda") else "cpu"

        if self.device_type == "cuda":
            pt_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            self.ctx = torch.amp.autocast(device_type="cuda", dtype=pt_dtype)
        else:
            self.ctx = nullcontext()

        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        model_cfg = ChessGPTConfig(**ckpt["model_cfg"])
        self.block_size = model_cfg.block_size
        self.stoi = ckpt["stoi"]
        self.itos = ckpt["itos"]
        self.iter_num = ckpt.get("iter_num", 0)
        self.best_val_loss = ckpt.get("best_val_loss", float("nan"))

        self.model = ChessGPT(model_cfg).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

    def encode(self, text):
        return [self.stoi[c] for c in text if c in self.stoi]

    @torch.no_grad()
    def sample_move(self, pgn_text, temperature=cfg.TEMPERATURE, max_chars=cfg.MAX_MOVE_CHARS):
        ids = self.encode(pgn_text)
        idx = torch.tensor([ids], dtype=torch.long, device=self.device)
        chars = []

        for _ in range(max_chars):
            idx_cond = idx[:, -self.block_size :]
            with self.ctx:
                logits, _ = self.model(idx_cond)
            logits = logits[:, -1, :]

            if temperature <= 0:
                next_id = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)

            ch = self.itos[next_id.item()]
            if ch in (" ", "\n"):
                break
            chars.append(ch)
            idx = torch.cat((idx, next_id), dim=1)

        return "".join(chars)

    def pick_move(self, board, moves, temperature=cfg.TEMPERATURE, retries=cfg.MAX_RETRIES):
        pgn = format_pgn(moves)
        last_raw = ""

        for attempt in range(retries):
            # bump temperature on retries so sampling doesn't repeat the same illegal move
            temp = temperature if attempt == 0 else max(temperature, 0.2) + 0.15 * attempt
            cand = self.sample_move(pgn, temperature=temp)
            last_raw = cand
            if not cand:
                continue
            try:
                move = board.parse_san(cand)
                return move, board.san(move)
            except ValueError:
                continue

        return None, last_raw


def play_cli(ckpt_path=cfg.CKPT_PATH, device=None, temperature=cfg.TEMPERATURE, color="white"):
    engine = ChessEngine(ckpt_path=ckpt_path, device=device)
    print(
        f"Loaded checkpoint (step {engine.iter_num}, val loss {engine.best_val_loss:.4f}) "
        f"on {engine.device}"
    )

    board = chess.Board()
    moves = []
    user_color = chess.WHITE if color == "white" else chess.BLACK

    while not board.is_game_over():
        print(f"\n{board}\n")

        if board.turn == user_color:
            raw = input("Your move (SAN, or 'quit'): ").strip()
            if raw.lower() in ("quit", "exit", "q"):
                break
            try:
                move = board.parse_san(raw)
                san = board.san(move)
            except ValueError:
                print(f"Illegal or invalid move: '{raw}'. Use SAN like e4, Nf3, O-O.")
                continue
            board.push(move)
            moves.append(san)
        else:
            move, san = engine.pick_move(board, moves, temperature=temperature)
            if move is None:
                print(f"Model failed to find a legal move (last attempt: '{san}'). You win.")
                return
            board.push(move)
            moves.append(san)
            print(f"ChessGPT played: {san}")

    if board.is_game_over():
        print(f"\n{board}\n")
        print(f"Game over: {board.result()} ({board.outcome().termination.name})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Play chess against ChessGPT in the terminal.")
    parser.add_argument("--ckpt", type=str, default=str(cfg.CKPT_PATH))
    parser.add_argument("--device", type=str, default=None, choices=["cpu", "cuda"])
    parser.add_argument("--temperature", type=float, default=cfg.TEMPERATURE)
    parser.add_argument("--color", type=str, default="white", choices=["white", "black"])
    args = parser.parse_args()
    play_cli(
        ckpt_path=args.ckpt,
        device=args.device,
        temperature=args.temperature,
        color=args.color,
    )
