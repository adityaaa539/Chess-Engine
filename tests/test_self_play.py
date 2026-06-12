import pytest
import numpy as np
import torch
import os
import tempfile
from network import ChessNet
from self_play import SelfPlayGame, ReplayBuffer, generate_games


def test_self_play_game():
    """Play one self-play game and assert that outputs are correct."""
    net = ChessNet(conv_filters=16, residual_blocks=1)  # small model for fast test
    # We use 5 simulations per move and temp_threshold=3 so it runs fast
    game = SelfPlayGame(net, num_simulations=5, temp_threshold=3)
    game_data = game.play()

    assert len(game_data) > 0, "Game data should not be empty."

    for board_tensor, policy_target, legal_mask, outcome in game_data:
        # Assert shapes
        assert board_tensor.shape == (19, 8, 8)
        assert policy_target.shape == (1858,)
        assert legal_mask.shape == (1858,)
        assert legal_mask.dtype == bool
        assert isinstance(outcome, float)

        # Assert policy targets sum to 1.0 (within float tolerance)
        assert np.isclose(policy_target.sum(), 1.0, atol=1e-5)

        # Assert outcomes are in {-1.0, 0.0, 1.0}
        assert outcome in [-1.0, 0.0, 1.0]


def test_replay_buffer():
    """Test ReplayBuffer add, sample, __len__, save, and load."""
    buffer = ReplayBuffer(max_size=100)

    # Assert initial length is 0
    assert len(buffer) == 0

    # Mock some game data
    p1 = np.random.rand(1858).astype(np.float32)
    p1 /= p1.sum()
    p2 = np.random.rand(1858).astype(np.float32)
    p2 /= p2.sum()
    mock_game_data = [
        (
            np.random.rand(19, 8, 8).astype(np.float32),
            p1,
            np.ones(1858, dtype=bool),
            1.0,
        ),
        (
            np.random.rand(19, 8, 8).astype(np.float32),
            p2,
            np.ones(1858, dtype=bool),
            -1.0,
        ),
    ]

    buffer.add_game(mock_game_data)

    assert len(buffer) == 2

    # Sample batch
    batch_size = 2
    board_tensors, policy_targets, value_targets, mask_tensors = buffer.sample(
        batch_size
    )

    # Assert shapes
    assert board_tensors.shape == (batch_size, 19, 8, 8)
    assert policy_targets.shape == (batch_size, 1858)
    assert value_targets.shape == (batch_size, 1)
    assert mask_tensors.shape == (batch_size, 1858)

    # Assert types
    assert isinstance(board_tensors, torch.Tensor)
    assert isinstance(policy_targets, torch.Tensor)
    assert isinstance(value_targets, torch.Tensor)
    assert isinstance(mask_tensors, torch.Tensor)

    # Test persistence (save/load)
    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = os.path.join(tmpdir, "buffer.pkl")
        buffer.save(save_path)

        new_buffer = ReplayBuffer(max_size=100)
        new_buffer.load(save_path)

        assert len(new_buffer) == 2
        # Verify first transition board values match
        assert np.array_equal(new_buffer.buffer[0][0], mock_game_data[0][0])


def test_worker_generate_games():
    """Test generating games using worker.py."""
    net = ChessNet(conv_filters=16, residual_blocks=1)
    buffer = ReplayBuffer(max_size=100)

    # Generate 1 game with 5 simulations per move
    games = generate_games(net, num_games=1, num_simulations=5, replay_buffer=buffer)

    assert len(games) == 1
    assert len(buffer) > 0
