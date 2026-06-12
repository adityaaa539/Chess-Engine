import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class ResidualBlock(nn.Module):
    """
    Standard AlphaZero residual block.
    Consists of two convolutional layers with batch normalization and skip connection.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return F.relu(out)


class ChessNet(nn.Module):
    """
    Deep Residual Neural Network for Chess evaluation and policy generation.
    Matches the standard AlphaZero architecture with:
    - 1 convolutional block
    - 19 residual blocks
    - 1 policy head (outputting logits for 1858 move representation)
    - 1 value head (outputting state evaluation in range [-1.0, 1.0])
    """

    def __init__(self, conv_filters: int = 256, residual_blocks: int = 19):
        super().__init__()

        # 1. Convolutional Block
        self.conv_block = nn.Sequential(
            nn.Conv2d(19, conv_filters, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(conv_filters),
            nn.ReLU(),
        )

        # 2. Residual Tower
        self.res_blocks = nn.ModuleList(
            [ResidualBlock(conv_filters) for _ in range(residual_blocks)]
        )

        # 3. Policy Head
        self.policy_head = nn.Sequential(
            nn.Conv2d(conv_filters, 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(2),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(2 * 8 * 8, 1858),
        )

        # 4. Value Head
        self.value_head = nn.Sequential(
            nn.Conv2d(conv_filters, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(1 * 8 * 8, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for a batch of encoded chess states.

        Args:
            x (torch.Tensor): Input tensor of shape (B, 19, 8, 8)

        Returns:
            tuple[torch.Tensor, torch.Tensor]: policy logits (B, 1858) and values (B, 1)
        """
        out = self.conv_block(x)
        for block in self.res_blocks:
            out = block(out)

        logits = self.policy_head(out)
        value = self.value_head(out)
        return logits, value

    def forward_with_mask(
        self, encoded_state: np.ndarray, legal_mask: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """
        Performs forward pass for a single state and filters out illegal moves before softmax.

        Args:
            encoded_state (np.ndarray): Array of shape (19, 8, 8)
            legal_mask (np.ndarray): Boolean array of shape (1858,)

        Returns:
            tuple[np.ndarray, float]: Policy probabilities (1858,) and scalar Value [-1.0, 1.0]
        """
        self.eval()
        with torch.no_grad():
            x = torch.tensor(encoded_state, dtype=torch.float32).unsqueeze(
                0
            )  # (1, 19, 8, 8)
            device = next(self.parameters()).device
            x = x.to(device)

            policy_logits, value = self(x)

            # Extract 1D logits
            logits = policy_logits.squeeze(0)
            mask_tensor = torch.tensor(legal_mask, dtype=torch.bool, device=device)

            # Mask out illegal moves with a large negative number before softmax
            masked_logits = torch.where(
                mask_tensor, logits, torch.tensor(-1e9, device=device)
            )
            policy_probs = F.softmax(masked_logits, dim=-1)

            return policy_probs.cpu().numpy(), value.item()

    def forward_batch(
        self, encoded_batch: np.ndarray, legal_masks: list[np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Performs batch forward pass and masks out illegal moves.

        Args:
            encoded_batch (np.ndarray): Array of shape (B, 19, 8, 8)
            legal_masks (list[np.ndarray]): List of B boolean masks of shape (1858,)

        Returns:
            tuple[np.ndarray, np.ndarray]: Policy probabilities of shape (B, 1858) and values of shape (B,)
        """
        self.eval()
        with torch.no_grad():
            x = torch.tensor(encoded_batch, dtype=torch.float32)  # (B, 19, 8, 8)
            device = next(self.parameters()).device
            x = x.to(device)

            policy_logits, values = self(x)

            # Convert list of masks to a batch tensor
            mask_tensor = torch.tensor(
                np.stack(legal_masks), dtype=torch.bool, device=device
            )

            # Apply mask batch-wise
            masked_logits = torch.where(
                mask_tensor, policy_logits, torch.tensor(-1e9, device=device)
            )
            policy_probs = F.softmax(masked_logits, dim=-1)

            return policy_probs.cpu().numpy(), values.squeeze(-1).cpu().numpy()
