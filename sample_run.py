import math
import sys
import os

from chess.board import ChessBoard, chess
from mcts.node import MCTSNode
from mcts.search import MCTSSearch


def main():
    print("====================================================")
    print("         Mini AlphaZero MCTS Demo Run               ")
    print("====================================================\n")

    # Set up a tactical chess position: White can capture a free queen on e4
    # FEN: 5rk1/5ppp/8/8/4q3/8/5PPP/4R1K1 w - - 0 1
    fen = "5rk1/5ppp/8/8/4q3/8/5PPP/4R1K1 w - - 0 1"
    print(f"Setting up position FEN: {fen}")
    board = ChessBoard(fen)
    print("Board representation:")
    print(board)
    print(f"\nActive player: {'White' if board.board.turn == chess.WHITE else 'Black'}")

    # Initialize MCTSSearch with 100 simulations
    simulations = 100
    print(f"\nRunning MCTS Search with {simulations} simulations...")
    search_obj = MCTSSearch(num_simulations=simulations)

    # We will build the search root manually here to extract stats for printout
    root = MCTSNode(state=board.clone(), parent=None, move=None)

    for _ in range(simulations):
        node = root

        # 1. Selection
        while not node.is_leaf() and not node.is_terminal():
            node = max(
                node.children.values(),
                key=lambda n: -n.Q
                + search_obj.c_puct * math.sqrt(math.log(node.N + 1) / (1 + n.N)),
            )

        # 2. Expansion
        if not node.is_terminal():
            legal_moves = node.state.get_legal_moves()
            priors = {m: 1.0 / len(legal_moves) for m in legal_moves}
            node.expand(priors)
            v = search_obj._run_rollout(node.state)
        else:
            v = node.state.get_outcome()

        # 4. Backpropagation
        search_obj._backpropagate(node, v)

    # Display statistics for all evaluated legal moves
    print("\nMove Search Statistics:")
    print("-" * 75)
    print(
        f"{'Move':<8} | {'Visits (N)':<10} | {'Total Value (W)':<15} | {'Q (opponent view)':<18} | {'Q (player view)':<15}"
    )
    print("-" * 75)

    sorted_children = sorted(root.children.items(), key=lambda x: x[1].N, reverse=True)
    for move, child in sorted_children:
        print(
            f"{move.uci():<8} | {child.N:<10} | {child.W:<15.2f} | {child.Q:<18.4f} | {-child.Q:<15.4f}"
        )
    print("-" * 75)

    best_move = max(root.children.keys(), key=lambda m: root.children[m].N)
    print(
        f"\nBest move selected by MCTS: {best_move.uci()} (visit count: {root.children[best_move].N})"
    )

    # Make the move on the board
    board.make_move(best_move)
    print("\nBoard after MCTS move:")
    print(board)
    print("====================================================")


if __name__ == "__main__":
    main()
