import collections
import pickle
import os
import torch
import numpy as np


class ReplayBuffer:
    """
    Stores training transitions generated during self-play.
    Provides batch sampling formatted as PyTorch tensors for neural network training.
    """

    def __init__(self, max_size: int = 100000):
        """
        Initializes the replay buffer.

        Args:
            max_size (int): Maximum number of positions to store. Older positions are discarded (FIFO).
        """
        self.max_size = max_size
        self.buffer = collections.deque(maxlen=max_size)

    def add_game(
        self, game_data: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]]
    ) -> None:
        """
        Adds all transition states from a completed game into the replay buffer.

        Args:
            game_data (list): List of state transition tuples from a SelfPlayGame.
        """
        for transition in game_data:
            self.buffer.append(transition)

    def sample(
        self, batch_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Samples a random batch of transitions from the buffer and formats them as PyTorch tensors.

        Args:
            batch_size (int): Size of the batch to sample.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                - board_tensors: Float tensor of shape (batch_size, 19, 8, 8)
                - policy_targets: Float tensor of shape (batch_size, 1858)
                - value_targets: Float tensor of shape (batch_size, 1)
                - mask_tensors: Boolean tensor of shape (batch_size, 1858)
        """
        if len(self.buffer) == 0:
            raise ValueError("Cannot sample from an empty ReplayBuffer.")

        # Sample indices (with replacement if we have fewer positions than the requested batch size)
        replace = len(self.buffer) < batch_size
        indices = np.random.choice(len(self.buffer), batch_size, replace=replace)

        # Collate states, policy targets, legal masks, and outcome values
        board_batch = np.stack([self.buffer[i][0] for i in indices])
        policy_batch = np.stack([self.buffer[i][1] for i in indices])
        mask_batch = np.stack([self.buffer[i][2] for i in indices])
        value_batch = np.array([self.buffer[i][3] for i in indices], dtype=np.float32)

        # Convert to torch tensors
        board_tensors = torch.tensor(board_batch, dtype=torch.float32)
        policy_targets = torch.tensor(policy_batch, dtype=torch.float32)
        mask_tensors = torch.tensor(mask_batch, dtype=torch.bool)
        value_targets = torch.tensor(value_batch, dtype=torch.float32).unsqueeze(
            1
        )  # Shape (B, 1)

        return board_tensors, policy_targets, value_targets, mask_tensors

    def __len__(self) -> int:
        """
        Returns the number of stored transitions.
        """
        return len(self.buffer)

    def save(self, path: str) -> None:
        """
        Saves the replay buffer contents to disk using pickle.

        Args:
            path (str): File path to save the buffer.
        """
        # Ensure parent directories exist
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(list(self.buffer), f)

    def load(self, path: str) -> None:
        """
        Loads the replay buffer contents from disk.

        Args:
            path (str): File path to load the buffer from.
        """
        if os.path.exists(path):
            with open(path, "rb") as f:
                data = pickle.load(f)
            self.buffer = collections.deque(data, maxlen=self.max_size)
        else:
            raise FileNotFoundError(f"No replay buffer file found at {path}")
