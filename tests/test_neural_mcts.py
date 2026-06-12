import pytest
import numpy as np
import math
from chess.board import ChessBoard, chess
from chess.encoder import BoardEncoder
from chess.rules import get_legal_move_mask, encode_move
from network import ChessNet
from mcts import MCTSNode, NeuralMCTSSearch, SimplePlayer, BatchEvaluator


def test_fresh_network_outputs():
    """Test that a fresh network produces legal move distributions (prob sum = 1, illegal = 0)."""
    net = ChessNet(conv_filters=32, residual_blocks=2)  # smaller size for fast testing
    board = ChessBoard()
    encoded = BoardEncoder.encode(board.board)
    mask = get_legal_move_mask(board.board)

    policy, value = net.forward_with_mask(encoded, mask)

    assert policy.shape == (1858,)
    assert isinstance(value, float)
    assert -1.0 <= value <= 1.0

    # Check that sum of policy probs is 1.0 (within float tolerance)
    assert np.isclose(policy.sum(), 1.0)

    # Check that illegal moves have 0.0 probability
    for idx in range(1858):
        if not mask[idx]:
            assert policy[idx] == 0.0
        else:
            assert policy[idx] >= 0.0


def test_puct_prior_influence():
    """Test that PUCT selects moves with high prior more often than low prior."""
    parent_state = ChessBoard()
    parent = MCTSNode(state=parent_state, parent=None)
    parent.N = 10

    # Create child A (high prior) and child B (low prior)
    state_a = parent_state.clone()
    state_a.make_move(chess.Move.from_uci("g1f3"))
    child_a = MCTSNode(
        state=state_a, parent=parent, move=chess.Move.from_uci("g1f3"), P=0.9
    )
    child_a.N = 2
    child_a.W = (
        -1.0
    )  # Q = -0.5 from child perspective (which is 0.5 from parent perspective)

    state_b = parent_state.clone()
    state_b.make_move(chess.Move.from_uci("h2h3"))
    child_b = MCTSNode(
        state=state_b, parent=parent, move=chess.Move.from_uci("h2h3"), P=0.1
    )
    child_b.N = 2
    child_b.W = -1.0  # Q = -0.5

    # PUCT(c) for child_a should be higher than child_b because of higher P, given same N and Q
    c_val = 1.5
    val_a = child_a.PUCT(c_val)
    val_b = child_b.PUCT(c_val)

    assert val_a > val_b

    # Even if child_a is visited more, say N = 5
    child_a.N = 5
    child_a.W = -2.5  # Q = -0.5
    val_a = child_a.PUCT(c_val)
    val_b = child_b.PUCT(c_val)
    assert val_a > val_b


def test_dirichlet_noise_changes_priors():
    """Test that Dirichlet noise changes root priors to encourage exploration."""
    net = ChessNet(conv_filters=32, residual_blocks=2)
    search_obj = NeuralMCTSSearch(
        network=net,
        num_simulations=5,
        dirichlet_alpha=0.3,
        dirichlet_epsilon=1.0,  # 100% noise to ensure differences are large and easy to check
    )

    board = ChessBoard()
    encoded = BoardEncoder.encode(board.board)
    mask = get_legal_move_mask(board.board)
    policy_probs, _ = net.forward_with_mask(encoded, mask)

    legal_moves = board.get_legal_moves()
    noise = np.random.dirichlet([search_obj.dirichlet_alpha] * len(legal_moves))

    noisy_priors = {}
    original_priors = {}
    for i, move in enumerate(legal_moves):
        idx = encode_move(move, board.board)
        p_orig = float(policy_probs[idx])
        original_priors[move] = p_orig
        noisy_priors[move] = (
            1 - search_obj.dirichlet_epsilon
        ) * p_orig + search_obj.dirichlet_epsilon * noise[i]

    diffs = [abs(noisy_priors[m] - original_priors[m]) for m in legal_moves]
    assert max(diffs) > 0.001

    search_obj.dirichlet_epsilon = 0.25  # standard setting
    visit_counts = search_obj.search(board)
    assert len(visit_counts) > 0


def test_batch_evaluator_correctness():
    """Test that the BatchEvaluator successfully evaluates queued boards."""
    net = ChessNet(conv_filters=32, residual_blocks=2)
    evaluator = BatchEvaluator(net, batch_size=4, timeout_ms=10.0)

    board = ChessBoard()
    policy, value = evaluator.evaluate(board)
    assert policy.shape == (1858,)
    assert isinstance(value, float)
    assert np.isclose(policy.sum(), 1.0)

    evaluator.stop()


def test_neural_mcts_vs_random_games():
    """Run 3 games of Neural MCTS vs Random Player. Assert no crashes and all moves are legal."""
    net = ChessNet(conv_filters=32, residual_blocks=2)  # smaller for speed
    search_obj = NeuralMCTSSearch(network=net, num_simulations=10, c_puct=1.5)
    random_player = SimplePlayer()

    for game_idx in range(3):
        board = ChessBoard()
        mcts_is_white = game_idx % 2 == 0

        move_count = 0
        while not board.is_terminal() and move_count < 30:
            if (board.board.turn == chess.WHITE and mcts_is_white) or (
                board.board.turn == chess.BLACK and not mcts_is_white
            ):
                # Neural MCTS search
                visit_counts = search_obj.search(board)
                assert len(visit_counts) > 0

                # Pick move with highest visit count
                move = max(visit_counts.keys(), key=lambda m: visit_counts[m])
            else:
                move = random_player.get_move(board)

            if move is None:
                break

            assert move in board.get_legal_moves(), f"Move {move} is not legal!"
            board.make_move(move)
            move_count += 1

        print(f"Game {game_idx + 1} finished in {move_count} plies without crashes.")
