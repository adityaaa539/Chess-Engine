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
                del sys.modules[k]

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

# Promotion pieces in order of suffix mapping: Q=0, R=1, B=2, N=3
PROMOTION_PIECES = [chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT]

# Directions for Queen-like moves: (delta_row, delta_col)
QUEEN_DIRECTIONS = [
    (1, 0),  # N
    (1, 1),  # NE
    (0, 1),  # E
    (-1, 1),  # SE
    (-1, 0),  # S
    (-1, -1),  # SW
    (0, -1),  # W
    (1, -1),  # NW
]

# Knight move jumps
KNIGHT_MOVES = [(2, 1), (2, -1), (-2, 1), (-2, -1), (1, 2), (1, -2), (-1, 2), (-1, -2)]


def _initialize_mappings():
    """
    Generates all 1858 geometrically valid moves on an 8x8 chessboard
    from the current player's perspective, sorts them by their flat AlphaZero
    index (from_square * 73 + move_type), and creates dense mappings.
    """
    valid_moves = []

    for from_sq in range(64):
        from_row = from_sq // 8
        from_col = from_sq % 8

        # Queen-like moves (56 types)
        for dir_idx, (dr, dc) in enumerate(QUEEN_DIRECTIONS):
            for dist in range(1, 8):
                to_row = from_row + dr * dist
                to_col = from_col + dc * dist
                if 0 <= to_row < 8 and 0 <= to_col < 8:
                    move_type = dir_idx * 7 + (dist - 1)
                    valid_moves.append((from_sq, move_type))

        # Knight moves (8 types)
        for idx, (dr, dc) in enumerate(KNIGHT_MOVES):
            to_row = from_row + dr
            to_col = from_col + dc
            if 0 <= to_row < 8 and 0 <= to_col < 8:
                move_type = 56 + idx
                valid_moves.append((from_sq, move_type))

        # Underpromotions (9 types): only from rank 7 (row 6) to rank 8 (row 7)
        if from_row == 6:
            for delta_col in [-1, 0, 1]:
                to_col = from_col + delta_col
                if 0 <= to_col < 8:
                    for promo_idx in range(3):
                        move_type = 56 + 8 + (delta_col + 1) * 3 + promo_idx
                        valid_moves.append((from_sq, move_type))

    # Sort the list of valid moves by their flat AlphaZero index
    valid_moves.sort(key=lambda x: x[0] * 73 + x[1])

    flat_to_dense = {}
    dense_to_flat = []

    for dense_idx, (from_sq, move_type) in enumerate(valid_moves):
        flat_idx = from_sq * 73 + move_type
        flat_to_dense[flat_idx] = dense_idx
        dense_to_flat.append((from_sq, move_type))

    return flat_to_dense, dense_to_flat


# Initialize global mapping tables
FLAT_TO_DENSE, DENSE_TO_FLAT = _initialize_mappings()


def encode_move(move: chess.Move, board: chess.Board) -> int:
    """
    Encodes a chess.Move into a dense index in range [0, 1857]
    from the current player's perspective.

    Args:
        move (chess.Move): The move to encode.
        board (chess.Board): The current board state.

    Returns:
        int: The dense move index.
    """
    from_sq = move.from_square
    to_sq = move.to_square
    promotion = move.promotion

    # Flip perspective if it is Black's turn to align with the model's perspective
    if board.turn == chess.BLACK:
        from_sq ^= 56
        to_sq ^= 56

    from_row = from_sq // 8
    from_col = from_sq % 8
    to_row = to_sq // 8
    to_col = to_sq % 8

    delta_row = to_row - from_row
    delta_col = to_col - from_col

    move_type = None

    # NOTE on Special Moves:
    # 1. Castling moves (e.g. e1g1, e8g8) are naturally represented as King moves of distance 2.
    #    python-chess handles them automatically, and our standard Queen-like checks encode them.
    # 2. En passant captures are pawn diagonal moves (distance 1).
    #    python-chess handles them automatically, and our standard Queen-like checks encode them.
    # 3. Promotions are handled explicitly below using the suffix mapping (Q=0, R=1, B=2, N=3).
    if promotion and promotion in [chess.ROOK, chess.BISHOP, chess.KNIGHT]:
        if to_row == 7:  # Must end on rank 8 from player perspective
            promo_idx = PROMOTION_PIECES.index(promotion)
            # Underpromotions (R=1, B=2, N=3) are mapped to move types 64 to 72
            direction_idx = delta_col + 1
            move_type = 56 + 8 + direction_idx * 3 + (promo_idx - 1)

    # Check for Knight moves
    elif (delta_row, delta_col) in KNIGHT_MOVES:
        move_type = 56 + KNIGHT_MOVES.index((delta_row, delta_col))

    # Check for Queen-like moves (including Queen promotions)
    else:
        for dir_idx, (dr, dc) in enumerate(QUEEN_DIRECTIONS):
            for dist in range(1, 8):
                if delta_row == dr * dist and delta_col == dc * dist:
                    move_type = dir_idx * 7 + (dist - 1)
                    break
            if move_type is not None:
                break

    if move_type is None:
        raise ValueError(
            f"Move {move} is not a geometrically valid move representation."
        )

    flat_idx = from_sq * 73 + move_type
    if flat_idx not in FLAT_TO_DENSE:
        raise ValueError(
            f"Move {move} (flat index {flat_idx}) is not in the valid move set."
        )

    return FLAT_TO_DENSE[flat_idx]


def decode_move(index: int, board: chess.Board) -> chess.Move:
    """
    Decodes a dense index in range [0, 1857] into a chess.Move
    from the current player's perspective.

    Args:
        index (int): The dense move index.
        board (chess.Board): The current board state.

    Returns:
        chess.Move: The decoded chess move.
    """
    if not (0 <= index < 1858):
        raise ValueError(f"Index {index} is out of range [0, 1857].")

    from_sq_flipped, move_type = DENSE_TO_FLAT[index]

    from_row_flipped = from_sq_flipped // 8
    from_col_flipped = from_sq_flipped % 8

    to_sq_flipped = None
    promotion = None

    if move_type < 56:
        # Queen-like move
        dir_idx = move_type // 7
        distance = (move_type % 7) + 1
        dr, dc = QUEEN_DIRECTIONS[dir_idx]
        to_row_flipped = from_row_flipped + dr * distance
        to_col_flipped = from_col_flipped + dc * distance
        to_sq_flipped = to_row_flipped * 8 + to_col_flipped

        # Handle Queen promotion if a pawn moves to the 8th rank
        orig_from_sq = from_sq_flipped
        if board.turn == chess.BLACK:
            orig_from_sq ^= 56
        piece = board.piece_at(orig_from_sq)
        if piece and piece.piece_type == chess.PAWN:
            if to_row_flipped == 7:
                promotion = chess.QUEEN

    elif move_type < 64:
        # Knight move
        dr, dc = KNIGHT_MOVES[move_type - 56]
        to_row_flipped = from_row_flipped + dr
        to_col_flipped = from_col_flipped + dc
        to_sq_flipped = to_row_flipped * 8 + to_col_flipped

    else:
        # Underpromotion (Rook, Bishop, Knight)
        promo_info = move_type - 64
        direction_idx = promo_info // 3
        piece_index = promo_info % 3

        delta_col = direction_idx - 1
        delta_row = 1

        to_row_flipped = from_row_flipped + delta_row
        to_col_flipped = from_col_flipped + delta_col
        to_sq_flipped = to_row_flipped * 8 + to_col_flipped

        # Mapping: 0 -> Rook (R=1), 1 -> Bishop (B=2), 2 -> Knight (N=3)
        promotion = [chess.ROOK, chess.BISHOP, chess.KNIGHT][piece_index]

    # Revert perspective flip if it is Black's turn
    if board.turn == chess.BLACK:
        from_sq = from_sq_flipped ^ 56
        to_sq = to_sq_flipped ^ 56
    else:
        from_sq = from_sq_flipped
        to_sq = to_sq_flipped

    return chess.Move(from_sq, to_sq, promotion=promotion)


def get_legal_move_mask(board: chess.Board) -> np.ndarray:
    """
    Generates a boolean mask indicating legal moves.

    Args:
        board (chess.Board): The current board state.

    Returns:
        np.ndarray: A boolean array of shape (1858,) where True indicates a legal move.
    """
    mask = np.zeros(1858, dtype=bool)
    for move in board.legal_moves:
        try:
            idx = encode_move(move, board)
            mask[idx] = True
        except ValueError:
            # Skip moves that cannot be encoded (e.g. invalid formatting, though legal moves should always encode)
            continue
    return mask
