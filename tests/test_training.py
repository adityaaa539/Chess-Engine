import pytest
import numpy as np
import torch
import os
import tempfile
import csv
from network.model import ChessNet
from network.train import Trainer
from network.scheduler import get_lr_scheduler
from network.loss_plotter import plot_losses
from self_play.replay_buffer import ReplayBuffer


def test_trainer_loss_and_step():
    """Test trainer loss computation and single training step."""
    net = ChessNet(conv_filters=16, residual_blocks=1)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01)

    with tempfile.TemporaryDirectory() as tmpdir:
        trainer = Trainer(model=net, optimizer=optimizer, device="cpu", log_dir=tmpdir)

        # Create a mock batch
        batch_size = 4
        boards = torch.rand(batch_size, 19, 8, 8)
        targets = torch.rand(batch_size, 1858)
        # Normalize targets to be probability distributions
        targets /= targets.sum(dim=-1, keepdim=True)
        values = torch.rand(batch_size, 1) * 2 - 1.0  # range [-1, 1]
        masks = torch.ones(batch_size, 1858, dtype=torch.bool)

        batch = (boards, targets, values, masks)

        # Test compute_loss
        total_loss, value_loss, policy_loss = trainer.compute_loss(batch)
        assert isinstance(total_loss, torch.Tensor)
        assert isinstance(value_loss, torch.Tensor)
        assert isinstance(policy_loss, torch.Tensor)
        assert total_loss.item() > 0.0

        # Test train_step
        metrics = trainer.train_step(batch)
        assert "total_loss" in metrics
        assert "value_loss" in metrics
        assert "policy_loss" in metrics
        assert trainer.global_step == 1

        # Test file was updated
        assert os.path.exists(trainer.csv_path)
        with open(trainer.csv_path, mode="r") as f:
            lines = list(csv.reader(f))
            assert len(lines) == 2  # header + 1 step row
            assert lines[1][0] == "1"


def test_lr_scheduler():
    """Test learning rate scheduler warmup and step decay behavior."""
    net = ChessNet(conv_filters=16, residual_blocks=1)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01)
    scheduler = get_lr_scheduler(optimizer)

    # 1. Warmup behavior
    # Step 0 (first step)
    lr_0 = scheduler.get_last_lr()[0]
    assert np.isclose(lr_0, 0.01 * 0.001)

    # Step 999 (last step of warmup)
    for _ in range(999):
        scheduler.step()
    lr_999 = scheduler.get_last_lr()[0]
    assert np.isclose(lr_999, 0.01)

    # 2. Check learning rate decay points
    # Fast-forward step state manually to test step boundaries
    # We initialize with last_epoch=399998 so the scheduler computes step 399,999
    scheduler_dec1 = get_lr_scheduler(optimizer, last_epoch=399998)
    assert np.isclose(scheduler_dec1.get_last_lr()[0], 0.01)

    scheduler_dec1.step()  # transition to step 400,000
    assert np.isclose(scheduler_dec1.get_last_lr()[0], 0.001)

    # Transition to step 600,000 (initialize with last_epoch=599998 to compute step 599,999)
    scheduler_dec2 = get_lr_scheduler(optimizer, last_epoch=599998)
    assert np.isclose(scheduler_dec2.get_last_lr()[0], 0.001)

    scheduler_dec2.step()  # transition to step 600,000
    assert np.isclose(scheduler_dec2.get_last_lr()[0], 0.0001)


def test_plot_losses_generation():
    """Test that plot_losses reads CSV metrics and saves a PNG successfully."""
    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = os.path.join(tmpdir, "test_losses.csv")
        plot_path = os.path.join(tmpdir, "test_plot.png")

        # 1. Write dummy data
        with open(csv_path, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "total_loss", "value_loss", "policy_loss"])
            writer.writerow([1, 2.5, 0.5, 2.0])
            writer.writerow([2, 2.1, 0.4, 1.7])
            writer.writerow([3, 1.8, 0.3, 1.5])

        # 2. Plot it
        plot_losses(csv_path, plot_path)

        # 3. Assert plot exists
        assert os.path.exists(plot_path)
        assert os.path.getsize(plot_path) > 0
