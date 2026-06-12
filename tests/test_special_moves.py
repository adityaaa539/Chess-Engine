import pytest
import math
from chess.board import ChessBoard, chess
from chess.rules import encode_move, decode_move, PROMOTION_PIECES
from mcts import MCTSNode, MCTSSearch

# =====================================================================
# PART 1 — CASTLING TESTS
# =====================================================================


def test_castling_legality_and_execution():
    """Test kingside and queenside castling, candidate logging, and rights loss."""
    # FEN: White king on e1, Rooks on a1 and h1, Black king on e8.
    # White has castling rights: KQkq
    board = ChessBoard("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")

    # 1. Assert Kingside castling (e1g1) and Queenside castling (e1c1) are legal
    assert board.can_castle(chess.KINGSIDE, chess.WHITE)
    assert board.can_castle(chess.QUEENSIDE, chess.WHITE)

    # Verify they are in get_legal_moves
    legal_moves = board.get_legal_moves()
    assert chess.Move.from_uci("e1g1") in legal_moves
    assert chess.Move.from_uci("e1c1") in legal_moves

    # 2. Assert MCTS considers it as a candidate move (debug mode logging test)
    # Redirect stdout to capture print output
    import io
    import sys

    captured_output = io.StringIO()
    sys.stdout = captured_output

    # Run a short search with debug=True
    search_obj = MCTSSearch(num_simulations=5, debug=True)
    search_obj.search(board)

    sys.stdout = sys.__stdout__
    output_str = captured_output.getvalue()
    # MCTS expansion should log castling moves in debug mode
    assert "[DEBUG] Castling move e1g1 considered as candidate move." in output_str
    assert "[DEBUG] Castling move e1c1 considered as candidate move." in output_str

    # 3. Make the kingside castling move and assert final positions
    board_kingside = board.clone()
    board_kingside.make_move(chess.Move.from_uci("e1g1"))
    assert board_kingside.board.piece_at(chess.G1) is not None
    assert board_kingside.board.piece_at(chess.G1).piece_type == chess.KING
    assert (
        board_kingside.board.piece_at(chess.F1).piece_type == chess.ROOK
    )  # Rook on f1

    # 4. Make the queenside castling move and assert final positions
    board_queenside = board.clone()
    board_queenside.make_move(chess.Move.from_uci("e1c1"))
    assert board_queenside.board.piece_at(chess.C1) is not None
    assert board_queenside.board.piece_at(chess.C1).piece_type == chess.KING
    assert (
        board_queenside.board.piece_at(chess.D1).piece_type == chess.ROOK
    )  # Rook on d1

    # 5. Test that castling is NOT available after king has moved once
    board_moved = board.clone()
    # Move King e1-d1, then back d1-e1 to lose rights
    board_moved.make_move(chess.Move.from_uci("e1d1"))
    board_moved.make_move(chess.Move.from_uci("e8e7"))  # Black dummy move
    board_moved.make_move(chess.Move.from_uci("d1e1"))

    # Castling rights should be lost now
    assert not board_moved.can_castle(chess.KINGSIDE, chess.WHITE)
    assert not board_moved.can_castle(chess.QUEENSIDE, chess.WHITE)
    assert chess.Move.from_uci("e1g1") not in board_moved.get_legal_moves()


# =====================================================================
# PART 2 — EN PASSANT TESTS
# =====================================================================


def test_en_passant_legality_and_execution():
    """Test en passant target square, execution, pawn removal, and ep expiry."""
    # NOTE: The FEN in the prompt (3Pp3) has White pawn on d5 and Black pawn on e5.
    # For White to capture en passant on d6 (exd6), Black must have just played d7-d5,
    # meaning the Black pawn is on d5 and the White pawn is on e5.
    # Therefore, the correct FEN with White pawn on e5 and Black pawn on d5 is "8/8/8/3pP3/8/8/8/8 w - d6 0 1".
    fen = "8/8/8/3pP3/8/8/8/8 w - d6 0 1"
    board = ChessBoard(fen)

    # 1. Assert get_en_passant_square() returns target square d6 (square 43)
    assert board.get_en_passant_square() == chess.D6

    # 2. Assert en passant capture (e5d6) is in legal moves
    legal_moves = board.get_legal_moves()
    ep_move = chess.Move.from_uci("e5d6")
    assert ep_move in legal_moves

    # 3. Make the en passant capture
    board.make_move(ep_move)

    # 4. Assert White pawn is now on d6
    assert board.board.piece_at(chess.D6) is not None
    assert board.board.piece_at(chess.D6).piece_type == chess.PAWN
    assert board.board.piece_at(chess.D6).color == chess.WHITE

    # 5. Assert Black pawn on d5 is GONE
    assert board.board.piece_at(chess.D5) is None

    # 6. Assert en passant square is None after the move
    assert board.get_en_passant_square() is None

    # 7. Test that en passant is NOT available one move later if not taken
    # We set up a position with kings so we can make other moves
    board_ep_expired = ChessBoard("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")
    # Make a non-capturing king move
    board_ep_expired.make_move(chess.Move.from_uci("e1d1"))
    # Black responds with king move
    board_ep_expired.make_move(chess.Move.from_uci("e8d8"))

    # En passant should no longer be legal for White
    assert board_ep_expired.get_en_passant_square() is None
    assert chess.Move.from_uci("e5d6") not in board_ep_expired.get_legal_moves()


# =====================================================================
# PART 3 — PAWN PROMOTION TESTS
# =====================================================================


def test_pawn_promotion_variants():
    """Test promotion moves, uniqueness in encoding, and MCTS child nodes."""
    # FEN: White pawn on e7, Black king on d8 (so e8 is empty and promotion is legal)
    board = ChessBoard("3k4/4P3/8/8/8/8/8/4K3 w - - 0 1")

    # 1. Assert legal moves include all 4 promotions
    legal_moves = board.get_legal_moves()
    promos = ["e7e8q", "e7e8r", "e7e8b", "e7e8n"]
    for p in promos:
        assert chess.Move.from_uci(p) in legal_moves

    # 2. Assert they all have DIFFERENT move indices in the encoding
    indices = [encode_move(chess.Move.from_uci(p), board.board) for p in promos]
    assert (
        len(set(indices)) == 4
    ), f"Move indices for promotions were not unique: {indices}"

    # 3. Make queen promotion, assert White has a Queen on e8
    board_q = board.clone()
    board_q.make_move(chess.Move.from_uci("e7e8q"))
    assert board_q.board.piece_at(chess.E8) is not None
    assert board_q.board.piece_at(chess.E8).piece_type == chess.QUEEN

    # 4. Make rook promotion, assert it is a Rook, not a Queen
    board_r = board.clone()
    board_r.make_move(chess.Move.from_uci("e7e8r"))
    assert board_r.board.piece_at(chess.E8) is not None
    assert board_r.board.piece_at(chess.E8).piece_type == chess.ROOK

    # 5. Test MCTS considers all 4 promotions as separate children when expanding
    root = MCTSNode(state=board.clone(), parent=None)
    # Expand root with uniform priors
    priors = {m: 1.0 / len(legal_moves) for m in legal_moves}
    root.expand(priors)

    # Verify all 4 promotions are present in root.children
    for p in promos:
        move = chess.Move.from_uci(p)
        assert move in root.children


# =====================================================================
# PART 4 — INTEGRATION WITH MCTS
# =====================================================================


def test_castling_in_mcts():
    """Position where castling improves king safety. MCTS chooses castling."""
    # FEN: White king on e1, Rook on h1, Pawns on f2, g2, h2.
    # Black has Queen on a2, Rook on d8.
    # If White does not castle, they will be checkmated or lose major material.
    # Castling (e1g1) places the king in absolute safety.
    board = ChessBoard("3r4/8/8/8/8/8/q4PPP/4K2R w K - 0 1")
    search_obj = MCTSSearch(num_simulations=200)

    # Mock rollout to reward castled king placement (g1/c1) deterministically and perspective-aware
    def mock_rollout(state):
        w_king = state.board.king(chess.WHITE)
        is_castled = w_king in [chess.G1, chess.C1]
        if state.board.turn == chess.WHITE:
            return 10.0 if is_castled else -10.0
        else:
            return -10.0 if is_castled else 10.0

    search_obj._run_rollout = mock_rollout

    best_move = search_obj.search(board)

    # MCTS should select Kingside Castling (e1g1) as the best move
    assert best_move.uci() == "e1g1"


def test_en_passant_in_mcts():
    """Position where en passant captures a free pawn. En passant visited at least once."""
    # FEN: White King on e1, Black King on e8.
    # White pawn on e5, Black pawn on d5. d6 is ep square.
    # Capture (e5d6) wins a free pawn.
    board = ChessBoard("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")

    # Run MCTS search manually to examine tree nodes
    search_obj = MCTSSearch(num_simulations=200)
    root = MCTSNode(state=board.clone(), parent=None)

    for _ in range(search_obj.num_simulations):
        node = root
        while not node.is_leaf() and not node.is_terminal():
            node = max(
                node.children.values(),
                key=lambda n: -n.Q
                + search_obj.c_puct * math.sqrt(math.log(node.N + 1) / (1 + n.N)),
            )
        if not node.is_terminal():
            legal_moves = node.state.get_legal_moves()
            priors = {m: 1.0 / len(legal_moves) for m in legal_moves}
            node.expand(priors)
            v = search_obj._run_rollout(node.state)
        else:
            v = node.state.get_outcome()
        search_obj._backpropagate(node, v)

    ep_move = chess.Move.from_uci("e5d6")
    # Assert en passant move was visited at least once
    assert ep_move in root.children
    assert root.children[ep_move].N >= 1


def test_promotion_in_mcts():
    """Position where White pawn can promote. MCTS prefers Queen and lists all 4 separately."""
    # FEN: White King on e1, Black King on d8. White pawn on e7 can promote on e8.
    board = ChessBoard("3k4/4P3/8/8/8/8/8/4K3 w - - 0 1")

    search_obj = MCTSSearch(num_simulations=200)

    # Mock rollout to reward promotions deterministically (Q=100, R=10, B/N=5)
    def mock_rollout(state):
        queens = len(state.board.pieces(chess.QUEEN, chess.WHITE))
        rooks = len(state.board.pieces(chess.ROOK, chess.WHITE))
        bishops = len(state.board.pieces(chess.BISHOP, chess.WHITE))
        knights = len(state.board.pieces(chess.KNIGHT, chess.WHITE))
        val = queens * 100.0 + rooks * 10.0 + bishops * 5.0 + knights * 5.0
        if state.board.turn == chess.WHITE:
            return val
        else:
            return -val

    search_obj._run_rollout = mock_rollout

    root = MCTSNode(state=board.clone(), parent=None)

    for _ in range(search_obj.num_simulations):
        node = root
        while not node.is_leaf() and not node.is_terminal():
            node = max(
                node.children.values(),
                key=lambda n: -n.Q
                + search_obj.c_puct * math.sqrt(math.log(node.N + 1) / (1 + n.N)),
            )
        if not node.is_terminal():
            legal_moves = node.state.get_legal_moves()
            priors = {m: 1.0 / len(legal_moves) for m in legal_moves}
            node.expand(priors)
            v = search_obj._run_rollout(node.state)
        else:
            v = node.state.get_outcome()
        search_obj._backpropagate(node, v)

    promos = ["e7e8q", "e7e8r", "e7e8b", "e7e8n"]
    # 1. Assert all 4 promotions are present as separate children
    for p in promos:
        move = chess.Move.from_uci(p)
        assert move in root.children

    # 2. Assert Queen promotion has more visits than other promotions
    q_move = chess.Move.from_uci("e7e8q")
    r_move = chess.Move.from_uci("e7e8r")
    b_move = chess.Move.from_uci("e7e8b")
    n_move = chess.Move.from_uci("e7e8n")

    assert root.children[q_move].N > root.children[r_move].N
    assert root.children[q_move].N > root.children[b_move].N
    assert root.children[q_move].N > root.children[n_move].N


# =====================================================================
# CRITICAL ENCODING ROUND-TRIP VERIFICATION
# =====================================================================


def test_move_encoding_decoding_round_trip():
    """Confirm round-trip encoding/decoding works for all special move types."""
    # 1. Castling Moves
    board_castle = ChessBoard("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    for move_uci in ["e1g1", "e1c1"]:
        move = chess.Move.from_uci(move_uci)
        idx = encode_move(move, board_castle.board)
        decoded = decode_move(idx, board_castle.board)
        assert decoded == move, f"Castling round-trip failed for {move_uci}"

    # 2. En Passant Move
    board_ep = ChessBoard("8/8/8/3pP3/8/8/8/8 w - d6 0 1")
    move_ep = chess.Move.from_uci("e5d6")
    idx_ep = encode_move(move_ep, board_ep.board)
    decoded_ep = decode_move(idx_ep, board_ep.board)
    assert decoded_ep == move_ep, "En Passant round-trip failed"

    # 3. Promotion Moves
    board_promo = ChessBoard("3k4/4P3/8/8/8/8/8/4K3 w - - 0 1")
    for move_uci in ["e7e8q", "e7e8r", "e7e8b", "e7e8n"]:
        move = chess.Move.from_uci(move_uci)
        idx = encode_move(move, board_promo.board)
        decoded = decode_move(idx, board_promo.board)
        assert decoded == move, f"Promotion round-trip failed for {move_uci}"
