import argparse

import chess
import chess.svg
import gradio as gr

import config as cfg
from engine import ChessEngine


def _replay(moves):
    board = chess.Board()
    for san in moves:
        board.push_san(san)
    return board


def _render_board(board, flipped=False):
    last_move = board.peek() if board.move_stack else None
    svg = chess.svg.board(board=board, lastmove=last_move, flipped=flipped, size=420)
    return f'<div style="display:flex;justify-content:center;">{svg}</div>'


def _move_log(moves):
    lines = []
    for i in range(0, len(moves), 2):
        num = i // 2 + 1
        white = moves[i]
        black = moves[i + 1] if i + 1 < len(moves) else ""
        lines.append(f"{num}. {white} {black}".strip())
    return "\n".join(lines)


def _game_over_text(board):
    outcome = board.outcome()
    reason = outcome.termination.name.replace("_", " ").lower() if outcome else "finished"
    return f"Game over: {board.result()} ({reason})"


def build_ui(engine):
    def start_game(side, temp):
        moves = []
        board = chess.Board()
        flipped = side == "Black"

        if side == "Black":
            move, san = engine.pick_move(board, moves, temperature=temp)
            if move is None:
                status = f"Model failed to open (tried '{san}'). Click New Game."
            else:
                board.push(move)
                moves.append(san)
                status = f"ChessGPT opened with {san}. Your turn."
        else:
            status = "New game started. You are playing White."

        return (
            {"moves": moves, "side": side},
            _render_board(board, flipped=flipped),
            status,
            _move_log(moves),
            "",
        )

    def submit_move(raw_move, state, temp):
        moves = list(state["moves"])
        side = state["side"]
        flipped = side == "Black"
        board = _replay(moves)

        if board.is_game_over():
            return state, _render_board(board, flipped), _game_over_text(board), _move_log(moves), ""

        san_in = raw_move.strip()
        if not san_in:
            return state, _render_board(board, flipped), "Enter a move in SAN (e.g. e4, Nf3, O-O).", _move_log(moves), ""

        try:
            user_move = board.parse_san(san_in)
            user_san = board.san(user_move)
        except ValueError:
            return (
                state,
                _render_board(board, flipped),
                f"Invalid move '{san_in}'. Try standard notation like e4, Nf3, or O-O.",
                _move_log(moves),
                raw_move,
            )

        board.push(user_move)
        moves.append(user_san)

        if board.is_game_over():
            new_state = {"moves": moves, "side": side}
            return new_state, _render_board(board, flipped), _game_over_text(board), _move_log(moves), ""

        ai_move, ai_san = engine.pick_move(board, moves, temperature=temp)
        if ai_move is None:
            new_state = {"moves": moves, "side": side}
            status = f"You played {user_san}. Model tried illegal move '{ai_san}' after retries — you win."
            return new_state, _render_board(board, flipped), status, _move_log(moves), ""

        board.push(ai_move)
        moves.append(ai_san)
        new_state = {"moves": moves, "side": side}

        if board.is_game_over():
            status = f"ChessGPT played {ai_san}. {_game_over_text(board)}"
        else:
            status = f"You played {user_san} | ChessGPT played {ai_san}. Your turn."

        return new_state, _render_board(board, flipped), status, _move_log(moves), ""

    init_board = _render_board(chess.Board(), flipped=False)
    subtitle = (
        f"Checkpoint step {engine.iter_num} | "
        f"val loss {engine.best_val_loss:.4f} | "
        f"device: {engine.device}"
    )

    with gr.Blocks(title="ChessGPT") as demo:
        gr.Markdown(f"## ChessGPT\n{subtitle}")
        game_state = gr.State({"moves": [], "side": "White"})

        with gr.Row():
            with gr.Column(scale=3):
                board_html = gr.HTML(value=init_board)
            with gr.Column(scale=2):
                status_box = gr.Textbox(
                    label="Status",
                    value="Game started. You are playing White.",
                    interactive=False,
                    lines=2,
                )
                move_input = gr.Textbox(
                    label="Your Move (SAN)",
                    placeholder="e4, Nf3, O-O, Qxd5...",
                )
                with gr.Row():
                    play_btn = gr.Button("Play Move", variant="primary")
                    reset_btn = gr.Button("New Game")

                side_radio = gr.Radio(["White", "Black"], value="White", label="Play As")
                temp_slider = gr.Slider(
                    minimum=0.0,
                    maximum=1.2,
                    step=0.05,
                    value=cfg.TEMPERATURE,
                    label="Temperature",
                )
                pgn_box = gr.Textbox(label="Moves", interactive=False, lines=8)

        outputs = [game_state, board_html, status_box, pgn_box, move_input]
        play_btn.click(submit_move, inputs=[move_input, game_state, temp_slider], outputs=outputs)
        move_input.submit(submit_move, inputs=[move_input, game_state, temp_slider], outputs=outputs)
        reset_btn.click(start_game, inputs=[side_radio, temp_slider], outputs=outputs)

    return demo


def main():
    parser = argparse.ArgumentParser(description="Launch the Gradio UI for ChessGPT.")
    parser.add_argument("--ckpt", type=str, default=str(cfg.CKPT_PATH))
    parser.add_argument("--device", type=str, default=None, choices=["cpu", "cuda"])
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    engine = ChessEngine(ckpt_path=args.ckpt, device=args.device)
    demo = build_ui(engine)
    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
