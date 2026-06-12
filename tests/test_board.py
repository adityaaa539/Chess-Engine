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

import pytest
import numpy as np
from chess.board import ChessBoard
from chess.encoder import BoardEncoder
from chess.rules import encode_move, decode_move, get_legal_move_mask


def test_starting_moves():
    """Test that starting position has exactly 20 legal moves."""
    board = ChessBoard()
    moves = board.get_legal_moves()
    assert len(moves) == 20, f"Expected 20 starting moves, got {len(moves)}"


def test_make_undo_move():
    """Test that make_move and undo_move work correctly."""
    board = ChessBoard()
    starting_fen = board.board.fen()

    # Push e2e4
    move = chess.Move.from_uci("e2e4")
    board.make_move(move)
    assert board.board.fen() != starting_fen
    assert board.board.piece_at(chess.E4) is not None
    assert board.board.piece_at(chess.E4).piece_type == chess.PAWN

    # Pop the move
    undone_move = board.undo_move()
    assert undone_move == move
    assert board.board.fen() == starting_fen


def test_encoder_shape():
    """Test that encoder output shape is (19, 8, 8) and dtype is float32."""
    board = ChessBoard()
    tensor = BoardEncoder.encode(board.board)
    assert tensor.shape == (19, 8, 8)
    assert tensor.dtype == np.float32


def test_encoder_perspective_flip():
    """Test that encoder changes when board flips perspective."""
    board = ChessBoard()

    # 1. White to move
    # White king should be at e1 (row 0, col 4) in current player king plane (plane 5)
    tensor_white = BoardEncoder.encode(board.board)
    assert tensor_white[5, 0, 4] == 1.0  # White King
    assert tensor_white[11, 7, 4] == 1.0  # Black King in opponent plane
    assert tensor_white[12, 0, 0] == 1.0  # White's turn indicator plane

    # Play a move to change turn to Black
    board.make_move(chess.Move.from_uci("e2e4"))

    # 2. Black to move
    # Black king is at e8 (row 7, col 4 on original board).
    # With perspective flip, the board is mirrored, so Black king should now be at row 0, col 4
    # in current player king plane (plane 5).
    tensor_black = BoardEncoder.encode(board.board)
    assert tensor_black[5, 0, 4] == 1.0  # Black King is now active player's King
    assert (
        tensor_black[11, 7, 4] == 1.0
    )  # White King at e1 is now opponent's King (mirrored from e1 to e8 -> row 7, col 4)
    assert (
        tensor_black[6, 4, 4] == 1.0
    )  # White Pawn at e4 is now opponent's Pawn (mirrored from e4 to e5 -> row 4, col 4)
    assert tensor_black[12, 0, 0] == 0.0  # Black's turn indicator plane


def test_terminal_checkmate():
    """Test that a simple checkmate (Fool's Mate) is detected as terminal and outcomes are correct."""
    board = ChessBoard()

    # Play Fool's mate: 1. f3 e5 2. g4 Qh4#
    board.make_move(chess.Move.from_uci("f2f3"))
    board.make_move(chess.Move.from_uci("e7e5"))
    board.make_move(chess.Move.from_uci("g2g4"))

    assert not board.is_terminal()

    board.make_move(chess.Move.from_uci("d8h4"))

    # Now the game is over by checkmate
    assert board.is_terminal()

    # The active player is White (whose turn it is to move, but they are checkmated)
    # Therefore, get_outcome() must return -1.0 for White
    assert board.get_outcome() == -1.0


def test_move_encoding_decoding_bijection():
    """Test that all legal moves in random-like positions can be encoded and decoded bijectively."""
    board = chess.Board()

    # Play a few moves to get a standard layout
    moves_to_play = ["e2e4", "e7e5", "g1f3", "b8c6", "d2d4", "e5d4"]
    for m in moves_to_play:
        board.push_uci(m)

    for move in board.legal_moves:
        idx = encode_move(move, board)
        decoded = decode_move(idx, board)
        assert (
            decoded == move
        ), f"Expected {move}, got {decoded} after encoding/decoding"


def test_legal_move_mask():
    """Test that the legal move mask matches legal moves count."""
    board = chess.Board()
    mask = get_legal_move_mask(board)
    assert mask.shape == (1858,)
    assert mask.sum() == 20
    assert mask.dtype == bool
