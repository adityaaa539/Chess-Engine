import sys
import os
import math

from chess.board import ChessBoard, chess
from mcts.search import MCTSSearch


def get_user_move(board):
    legal_moves = board.get_legal_moves()
    legal_ucis = [m.uci() for m in legal_moves]

    while True:
        try:
            user_input = input(
                "\nEnter your move (UCI e.g. 'e2e4' or SAN e.g. 'Nf3', 'O-O', 'exd6') or 'quit' to exit: "
            ).strip()
            if user_input.lower() in ["quit", "exit", "q"]:
                return None

            move = None

            # 1. Try parsing as standard UCI (4 or 5 chars)
            try:
                move = chess.Move.from_uci(user_input)
            except ValueError:
                pass

            # 2. Try parsing as SAN (Standard Algebraic Notation, e.g., exd6 for en passant, O-O for castling)
            if move is None or move not in legal_moves:
                try:
                    move = board.board.parse_san(user_input)
                except Exception:
                    pass

            # 3. If it's a 4-char UCI promotion without suffix (e.g. "e7e8"), prompt user to select a piece
            if (move is None or move not in legal_moves) and len(user_input) == 4:
                try:
                    temp_move = chess.Move.from_uci(user_input + "q")
                    if temp_move in legal_moves:
                        promo_choice = (
                            input(
                                "Select promotion piece - Queen (q), Rook (r), Bishop (b), Knight (n) [default q]: "
                            )
                            .strip()
                            .lower()
                        )
                        suffix = "q"
                        if promo_choice in ["r", "rook"]:
                            suffix = "r"
                        elif promo_choice in ["b", "bishop"]:
                            suffix = "b"
                        elif promo_choice in ["n", "knight"]:
                            suffix = "n"
                        move = chess.Move.from_uci(user_input + suffix)
                except ValueError:
                    pass

            if move in legal_moves:
                return move
            else:
                print(
                    f"Move '{user_input}' is not legal. Legal moves are: {', '.join(sorted(legal_ucis))}"
                )
        except Exception as e:
            print(
                f"Error parsing move: {e}. Please enter moves in standard UCI or SAN format."
            )


def main():
    print("====================================================")
    print("      Play Chess Against Mini AlphaZero MCTS        ")
    print("====================================================")

    # Select color
    while True:
        color_choice = (
            input("Choose your color - White (w) or Black (b): ").strip().lower()
        )
        if color_choice in ["w", "white"]:
            user_color = chess.WHITE
            break
        elif color_choice in ["b", "black"]:
            user_color = chess.BLACK
            break
        else:
            print("Invalid choice. Enter 'w' or 'b'.")

    # Select simulations
    while True:
        sims_input = input(
            "Enter MCTS simulations per move (default 100, higher is stronger but slower): "
        ).strip()
        if not sims_input:
            num_simulations = 100
            break
        try:
            num_simulations = int(sims_input)
            if num_simulations > 0:
                break
            print("Please enter a positive integer.")
        except ValueError:
            print("Please enter a valid integer.")

    # Select debug mode
    debug_input = (
        input("Enable MCTS search debug logging? (y/n) [default n]: ").strip().lower()
    )
    debug_mode = debug_input in ["y", "yes"]

    board = ChessBoard()
    search_engine = MCTSSearch(num_simulations=num_simulations, debug=debug_mode)

    print("\nGame started! Good luck!")
    print("====================================================")

    while not board.is_terminal():
        print("\nCurrent Board State:")
        print(board)

        # Check whose turn it is
        if board.board.turn == user_color:
            # User's turn
            print("\nYour Turn!")
            move = get_user_move(board)
            if move is None:
                print("Game exited by user.")
                return
            board.make_move(move)
        else:
            # MCTS turn
            print(f"\nMCTS is searching ({num_simulations} simulations)...")
            move = search_engine.search(board)
            if move is None:
                print("MCTS could not find any legal moves. Game over.")
                break
            print(f"MCTS plays: {move.uci()}")
            board.make_move(move)

    print("\nFinal Board State:")
    print(board)
    print("\n====================================================")
    outcome = board.board.outcome(claim_draw=True)
    if outcome is None:
        print("Game ended in a draw (moves exceeded or manual quit).")
    elif outcome.winner is None:
        print("Game ended in a draw!")
    elif outcome.winner == user_color:
        print("Congratulations! You won!")
    else:
        print("MCTS wins! Better luck next time.")
    print("====================================================")


if __name__ == "__main__":
    main()
