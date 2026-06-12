import sys
import os
import importlib.util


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
                del sys.modules["chess"]

        _spec = importlib.util.find_spec("chess")

    finally:
        # Restore sys.path and sys.modules
        sys.path = _sys_path
        for k, v in _orig_modules.items():
            sys.modules[k] = v

    # Load and execute the global chess module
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

import numpy as np


class BoardEncoder:
    """
    Encodes a chess.Board state into a (19, 8, 8) numpy float32 tensor
    from the perspective of the current player.
    """

    @staticmethod
    def encode(board: chess.Board) -> np.ndarray:
        """
        Converts a chess.Board state into a (19, 8, 8) float32 numpy array.

        Args:
            board (chess.Board): The board to encode.

        Returns:
            np.ndarray: A (19, 8, 8) float32 numpy array representing the board.
        """
        # Initialize the tensor
        tensor = np.zeros((19, 8, 8), dtype=np.float32)

        # CRITICAL: always encode from CURRENT PLAYER perspective, not always white.
        # If it is Black's turn, we mirror the board vertically and swap colors.
        # This aligns Black's pieces to White's perspective at the bottom of the board.
        # WHY: This allows the neural network to be color-agnostic, learning a single
        # policy and value representation regardless of the actual color of the pieces.
        is_black_turn = board.turn == chess.BLACK
        if is_black_turn:
            working_board = board.mirror()
        else:
            working_board = board

        # Map chess piece types to plane offsets
        # Pieces: Pawn, Knight, Bishop, Rook, Queen, King
        piece_types = [
            chess.PAWN,
            chess.KNIGHT,
            chess.BISHOP,
            chess.ROOK,
            chess.QUEEN,
            chess.KING,
        ]

        # Planes 0-5: current player pieces (White on the working_board)
        for i, piece_type in enumerate(piece_types):
            for sq in working_board.pieces(piece_type, chess.WHITE):
                row = sq // 8
                col = sq % 8
                tensor[i, row, col] = 1.0

        # Planes 6-11: opponent pieces (Black on the working_board)
        for i, piece_type in enumerate(piece_types):
            for sq in working_board.pieces(piece_type, chess.BLACK):
                row = sq // 8
                col = sq % 8
                tensor[6 + i, row, col] = 1.0

        # Plane 12: current player color (all 1s if White on the original board, all 0s if Black)
        if board.turn == chess.WHITE:
            tensor[12, :, :] = 1.0
        else:
            tensor[12, :, :] = 0.0

        # Plane 13: kingside castling right of the current player
        # On the working_board, the current player is White.
        if working_board.has_kingside_castling_rights(chess.WHITE):
            tensor[13, :, :] = 1.0

        # Plane 14: queenside castling right of the current player
        if working_board.has_queenside_castling_rights(chess.WHITE):
            tensor[14, :, :] = 1.0

        # Plane 15: en passant square
        # We mark the en passant TARGET square (where the capturing pawn lands) if it exists,
        # NOT the square of the captured pawn itself.
        # For example, if Black double-steps d7-d5, the en passant target square is d6,
        # which is where the capturing pawn lands when executing exd6.
        if working_board.ep_square is not None:
            row = working_board.ep_square // 8
            col = working_board.ep_square % 8
            tensor[15, row, col] = 1.0

        # Planes 16-18: repetition counters
        # We check repetitions on the original board to utilize its full history.
        if board.is_repetition(2):
            tensor[16, :, :] = 1.0
        if board.is_repetition(3):
            tensor[17, :, :] = 1.0
        if board.is_repetition(4):
            tensor[18, :, :] = 1.0

        return tensor
