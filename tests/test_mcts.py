import pytest
from chess.board import ChessBoard, chess
from mcts import MCTSNode, MCTSSearch, SimplePlayer


def test_mcts_backpropagation_updates():
    """Test that MCTS backpropagation updates N and W correctly."""
    grandparent = MCTSNode(state=ChessBoard(), parent=None)
    parent = MCTSNode(state=ChessBoard(), parent=grandparent)
    leaf = MCTSNode(state=ChessBoard(), parent=parent)

    search_obj = MCTSSearch(num_simulations=1)
    # Backpropagate value 1.0 from leaf
    search_obj._backpropagate(leaf, 1.0)

    assert leaf.N == 1
    assert leaf.W == 1.0

    assert parent.N == 1
    assert parent.W == -1.0

    assert grandparent.N == 1
    assert grandparent.W == 1.0


def test_mcts_sign_flip():
    """
    Test sign flip: after backprop of value +1 from parent's perspective
    (which is -1.0 from leaf's perspective), parent node W increases, grandparent W decreases.
    """
    grandparent = MCTSNode(state=ChessBoard(), parent=None)
    parent = MCTSNode(state=ChessBoard(), parent=grandparent)
    leaf = MCTSNode(state=ChessBoard(), parent=parent)

    search_obj = MCTSSearch(num_simulations=1)

    # Check that initially values are 0
    assert parent.W == 0.0
    assert grandparent.W == 0.0

    # Backpropagate -1.0 from the leaf's perspective.
    # A loss of -1.0 for the leaf player is a win of +1.0 for the parent,
    # and a loss of -1.0 for the grandparent player.
    search_obj._backpropagate(leaf, -1.0)

    # Parent's W should increase by 1.0 (from 0.0 to 1.0)
    assert parent.W == 1.0
    # Grandparent's W should decrease by 1.0 (from 0.0 to -1.0)
    assert grandparent.W == -1.0


def test_mcts_capture_free_queen():
    """Test that MCTS picks a move to capture an undefended queen."""
    # Set up a position: White has a rook on e1, Black has a queen on e4 undefended.
    # No other pieces except kings and a defending black rook on f8 (preventing back-rank mate).
    # FEN: 5rk1/5ppp/8/8/4q3/8/5PPP/4R1K1 w - - 0 1
    # White to move: Rxe4 wins a queen.
    board = ChessBoard("5rk1/5ppp/8/8/4q3/8/5PPP/4R1K1 w - - 0 1")

    # 100 simulations should be plenty to discover Rxe4 is winning.
    search_obj = MCTSSearch(num_simulations=100)
    best_move = search_obj.search(board)

    # Rxe4 in UCI is "e1e4"
    assert best_move.uci() == "e1e4"


def test_mcts_vs_random():
    """Run MCTS player vs random player for 10 games, assert MCTS wins at least 6."""
    mcts_wins = 0
    random_wins = 0
    draws = 0

    # Use 40 simulations per move to allow a real search and quick checkmates.
    mcts_search = MCTSSearch(num_simulations=40)
    random_player = SimplePlayer()

    for game_idx in range(10):
        board = ChessBoard()
        mcts_is_white = game_idx % 2 == 0

        move_count = 0
        # Limit to 150 ply to prevent long random endgames
        while not board.is_terminal() and move_count < 150:
            if (board.board.turn == chess.WHITE and mcts_is_white) or (
                board.board.turn == chess.BLACK and not mcts_is_white
            ):
                move = mcts_search.search(board)
            else:
                move = random_player.get_move(board)

            if move is None:
                break
            board.make_move(move)
            move_count += 1

        outcome = board.board.outcome(claim_draw=True)
        if outcome is not None:
            if outcome.winner is not None:
                if outcome.winner == chess.WHITE:
                    winner_is_mcts = mcts_is_white
                else:
                    winner_is_mcts = not mcts_is_white

                if winner_is_mcts:
                    mcts_wins += 1
                else:
                    random_wins += 1
            else:
                draws += 1
        else:
            # Truncated game: evaluate winner based on material balance
            piece_values = {
                chess.PAWN: 1.0,
                chess.KNIGHT: 3.0,
                chess.BISHOP: 3.0,
                chess.ROOK: 5.0,
                chess.QUEEN: 9.0,
                chess.KING: 0.0,
            }
            score = 0.0
            for square in chess.SQUARES:
                piece = board.board.piece_at(square)
                if piece is not None:
                    val = piece_values[piece.piece_type]
                    if piece.color == chess.WHITE:
                        score += val
                    else:
                        score -= val

            if score > 0:  # White has more material
                if mcts_is_white:
                    mcts_wins += 1
                else:
                    random_wins += 1
            elif score < 0:  # Black has more material
                if not mcts_is_white:
                    mcts_wins += 1
                else:
                    random_wins += 1
            else:
                draws += 1

    print(f"MCTS wins: {mcts_wins}, Random wins: {random_wins}, Draws: {draws}")
    assert mcts_wins >= 6, f"MCTS only won {mcts_wins}/10 games against random player."


def test_tree_visualizer():
    from mcts.tree_visualizer import export_tree_to_json

    grandparent = MCTSNode(state=ChessBoard(), parent=None)
    move_1 = chess.Move.from_uci("g1f3")
    parent = MCTSNode(state=ChessBoard(), parent=grandparent, move=move_1)
    move_2 = chess.Move.from_uci("e7e5")
    leaf = MCTSNode(state=ChessBoard(), parent=parent, move=move_2)

    # Setup node children mapping
    grandparent.children[move_1] = parent
    parent.children[move_2] = leaf

    # Setup visits
    grandparent.N = 10
    parent.N = 6
    leaf.N = 3

    tree_dict = export_tree_to_json(grandparent, max_depth=3)
    assert tree_dict["move"] == "Root"
    assert tree_dict["visits"] == 10
    assert len(tree_dict["children"]) == 1
    assert tree_dict["children"][0]["move"] == "g1f3"
    assert tree_dict["children"][0]["visits"] == 6
    assert tree_dict["children"][0]["children"][0]["move"] == "e7e5"
    assert tree_dict["children"][0]["children"][0]["visits"] == 3
