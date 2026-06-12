import sys
import os
import importlib.util
import copy


def _import_global_chess():
    """
    Dynamically imports the third-party 'chess' library without shadowing
    by the local 'chess' package namespace, caching it to preserve class identities.
    """
    if "global_chess" in sys.modules:
        return sys.modules["global_chess"]

    _sys_path = sys.path.copy()
    _orig_modules = {}

    try:
        # 1. Filter local paths from sys.path
        for p in list(sys.path):
            abs_p = os.path.abspath(p) if p else os.getcwd()
            if (
                os.path.isdir(os.path.join(abs_p, "chess"))
                and "site-packages" not in abs_p
                and "Lib" not in abs_p
            ):
                while p in sys.path:
                    sys.path.remove(p)

        # 2. Temporarily remove 'chess' and all submodules from sys.modules
        for k in list(sys.modules.keys()):
            if k == "chess" or k.startswith("chess."):
                _orig_modules[k] = sys.modules[k]
                del sys.modules[k]

        _spec = importlib.util.find_spec("chess")

    finally:
        # Restore sys.path and sys.modules
        sys.path = _sys_path
        for k, v in _orig_modules.items():
            sys.modules[k] = v

    # Load the global chess module structure
    _global_chess = importlib.util.module_from_spec(_spec)

    _sys_path_exec = sys.path.copy()
    _orig_modules_exec = {}
    try:
        # Keep sys.path filtered during execution as well
        for p in list(sys.path):
            abs_p = os.path.abspath(p) if p else os.getcwd()
            if (
                os.path.isdir(os.path.join(abs_p, "chess"))
                and "site-packages" not in abs_p
                and "Lib" not in abs_p
            ):
                while p in sys.path:
                    sys.path.remove(p)

        # Swap 'chess' in sys.modules to the global one during execution
        for k in list(sys.modules.keys()):
            if k == "chess" or k.startswith("chess."):
                _orig_modules_exec[k] = sys.modules[k]
                del sys.modules[k]
        sys.modules["chess"] = _global_chess

        _spec.loader.exec_module(_global_chess)
    finally:
        sys.path = _sys_path_exec
        if "chess" in sys.modules:
            del sys.modules["chess"]
        for k, v in _orig_modules_exec.items():
            sys.modules[k] = v

    sys.modules["global_chess"] = _global_chess
    return _global_chess


chess = _import_global_chess()
chess.KINGSIDE = True
chess.QUEENSIDE = False


class ChessBoard:
    """
    A wrapper around the python-chess Board class that provides a clean interface
    suitable for Monte Carlo Tree Search (MCTS) and reinforcement learning algorithms.
    """

    def __init__(self, fen: str = None):
        """
        Initializes the chess board.

        Args:
            fen (str, optional): FEN string representing the starting position.
                                 Defaults to the standard starting position if None.
        """
        if fen is not None:
            self.board = chess.Board(fen)
        else:
            self.board = chess.Board()

    def make_move(self, move: chess.Move) -> None:
        """
        Applies a move to the board.

        Args:
            move (chess.Move): The move to apply.
        """
        self.board.push(move)

    def undo_move(self) -> chess.Move:
        """
        Undoes the last move made on the board and returns it.

        Returns:
            chess.Move: The move that was undone.
        """
        return self.board.pop()

    def get_legal_moves(self) -> list[chess.Move]:
        """
        Generates all legal moves for the current board state.

        Returns:
            list[chess.Move]: A list of legal moves.
        """
        return list(self.board.legal_moves)

    def is_terminal(self) -> bool:
        """
        Checks if the board state represents a terminal game state (e.g. checkmate,
        stalemate, draw by repetition, insufficient material, 50-move rule).

        Returns:
            bool: True if the game is over, False otherwise.
        """
        return self.board.is_game_over(claim_draw=True)

    def get_outcome(self) -> float:
        """
        Gets the outcome of the game from the perspective of the current player to move.

        Returns:
            float: +1.0 if the current player wins, -1.0 if the current player loses (checkmated),
                   0.0 if the game is a draw. If the game is not terminal, returns 0.0.
        """
        outcome = self.board.outcome(claim_draw=True)
        if outcome is None:
            return 0.0

        if outcome.winner is None:
            # Draw
            return 0.0

        # In chess, if the game is over and there is a winner, the player to move
        # (active player) has lost because they are the one in checkmate.
        if outcome.winner == self.board.turn:
            return 1.0
        else:
            return -1.0

    def clone(self) -> "ChessBoard":
        """
        Creates a deep clone of the board state. This is crucial for MCTS
        where we simulate moves on copied board states without affecting the main search.

        Returns:
            ChessBoard: A deep copy of the current ChessBoard.
        """
        cloned = ChessBoard()
        cloned.board = self.board.copy()
        return cloned

    def __str__(self) -> str:
        """
        Returns a human-readable ASCII representation of the chessboard.

        Returns:
            str: The text display of the board.
        """
        return str(self.board)

    def can_castle(self, side: str | bool, color: bool) -> bool:
        """
        Checks if castling is legal for the given side and color.

        Args:
            side (str | bool): chess.KINGSIDE (True) or chess.QUEENSIDE (False), or string equivalents.
            color (bool): chess.WHITE (True) or chess.BLACK (False).

        Returns:
            bool: True if castling is legal under all chess rules, False otherwise.
        """
        # Map string/other representations of side to boolean constants
        if side in ["kingside", "KINGSIDE"]:
            is_kingside = True
        elif side in ["queenside", "QUEENSIDE"]:
            is_kingside = False
        else:
            is_kingside = bool(side)

        original_turn = self.board.turn
        self.board.turn = color
        try:
            if color == chess.WHITE:
                move = chess.Move.from_uci("e1g1" if is_kingside else "e1c1")
            else:
                move = chess.Move.from_uci("e8g8" if is_kingside else "e8c8")
            return move in self.board.legal_moves
        finally:
            self.board.turn = original_turn

    def get_en_passant_square(self) -> int | None:
        """
        Returns the current en passant target square as a chess.Square (int) or None.

        Returns:
            int | None: The en passant square index or None.
        """
        return self.board.ep_square
