import random
from chess.board import chess, ChessBoard


class SimplePlayer:
    """
    A simple random chess player.
    Picks a random legal move from the current board state.
    Used for testing and baseline evaluation of MCTS.
    """

    def get_move(self, board: ChessBoard) -> chess.Move:
        """
        Selects a random legal move from the given board.

        Args:
            board (ChessBoard): The current board state.

        Returns:
            chess.Move: A randomly selected legal move, or None if no legal moves exist.
        """
        legal_moves = board.get_legal_moves()
        if not legal_moves:
            return None
        return random.choice(legal_moves)
