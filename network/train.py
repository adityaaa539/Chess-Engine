import os
import csv
import torch
import torch.nn.functional as F
from tqdm import tqdm


class Trainer:
    """
    Handles the training loop for the ChessNet model, computes value and policy losses,
    updates gradients, and logs training metrics to a CSV history file.
    """

    def __init__(self, model, optimizer, device: str = "cpu", log_dir: str = "./logs"):
        """
        Initializes the trainer.

        Args:
            model (nn.Module): The ChessNet model.
            optimizer (Optimizer): The PyTorch optimizer.
            device (str): Device to run training on ("cpu", "cuda", "mps"). Defaults to "cpu".
            log_dir (str): Directory where CSV metrics will be saved. Defaults to "./logs".
        """
        self.model = model
        self.optimizer = optimizer
        self.device = torch.device(device)
        self.log_dir = log_dir
        self.global_step = 0

        # Create logging directory and initialize CSV file
        os.makedirs(log_dir, exist_ok=True)
        self.csv_path = os.path.join(log_dir, "loss_history.csv")

        # Write headers if file is new
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, mode="w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["step", "total_loss", "value_loss", "policy_loss"])

    def compute_loss(
        self, batch: tuple
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Computes the policy loss (masked cross entropy / KL divergence) and value loss (MSE).

        Args:
            batch (tuple): A batch tuple from ReplayBuffer:
                           (board_tensors, policy_targets, value_targets, mask_tensors)

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]: total_loss, value_loss, policy_loss
        """
        boards, targets, values, masks = batch

        # Move tensors to training device
        boards = boards.to(self.device)
        targets = targets.to(self.device)
        values = values.to(self.device)
        masks = masks.to(self.device)

        # Forward pass through model
        logits, predicted_values = self.model(boards)

        # 1. Value Loss: Mean Squared Error (MSE)
        value_loss = F.mse_loss(predicted_values, values)

        # 2. Policy Loss: KL-divergence style cross-entropy with legal move masking
        # Apply legal mask to logits before computing log_softmax by setting illegal logits to -1e9
        masked_logits = torch.where(
            masks, logits, torch.tensor(-1e9, device=self.device)
        )
        log_probs = F.log_softmax(masked_logits, dim=-1)

        # Calculate loss: -sum(targets * log_probs) / batch_size
        policy_loss = -torch.sum(targets * log_probs) / logits.size(0)

        # 3. Total Loss
        total_loss = value_loss + policy_loss

        return total_loss, value_loss, policy_loss

    def train_step(self, batch: tuple) -> dict[str, float]:
        """
        Runs a single optimization step.

        Args:
            batch (tuple): Batch of transition tensors.

        Returns:
            dict[str, float]: Dictionary containing step losses.
        """
        self.model.train()
        self.optimizer.zero_grad()

        total_loss, value_loss, policy_loss = self.compute_loss(batch)
        total_loss.backward()
        self.optimizer.step()

        self.global_step += 1

        # Log to CSV
        with open(self.csv_path, mode="a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    self.global_step,
                    total_loss.item(),
                    value_loss.item(),
                    policy_loss.item(),
                ]
            )

        return {
            "total_loss": total_loss.item(),
            "value_loss": value_loss.item(),
            "policy_loss": policy_loss.item(),
        }

    def train_epoch(
        self, replay_buffer, batch_size: int = 256, steps: int = 1000, scheduler=None
    ) -> dict[str, float]:
        """
        Runs training for a set number of steps by sampling from the replay buffer.

        Args:
            replay_buffer (ReplayBuffer): The self-play replay buffer.
            batch_size (int): Batch size. Defaults to 256.
            steps (int): Number of training steps to perform. Defaults to 1000.
            scheduler (LRScheduler, optional): Learning rate scheduler to step after each train_step.

        Returns:
            dict[str, float]: Average losses over the epoch.
        """
        total_total_loss = 0.0
        total_value_loss = 0.0
        total_policy_loss = 0.0

        progress_bar = tqdm(
            range(steps), desc=f"Training epoch steps (total: {self.global_step})"
        )
        for _ in progress_bar:
            batch = replay_buffer.sample(batch_size)
            metrics = self.train_step(batch)

            total_total_loss += metrics["total_loss"]
            total_value_loss += metrics["value_loss"]
            total_policy_loss += metrics["policy_loss"]

            if scheduler is not None:
                scheduler.step()

            # Update progress bar suffix metrics
            progress_bar.set_postfix(
                {
                    "loss": f"{metrics['total_loss']:.4f}",
                    "val_loss": f"{metrics['value_loss']:.4f}",
                    "pol_loss": f"{metrics['policy_loss']:.4f}",
                }
            )

        avg_metrics = {
            "total_loss": total_total_loss / steps,
            "value_loss": total_value_loss / steps,
            "policy_loss": total_policy_loss / steps,
        }
        return avg_metrics
