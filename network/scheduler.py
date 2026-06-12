import torch
from torch.optim.lr_scheduler import LambdaLR


def get_lr_scheduler(optimizer, last_epoch: int = -1) -> LambdaLR:
    """
    Creates a custom learning rate scheduler with:
    - Linear warmup for the first 1000 steps (scaling multiplier from 0.001 to 1.0)
    - Base learning rate: 0.01 (assumes optimizer was initialized with lr=0.01)
    - Drop to 0.001 (0.1x) at step 400,000
    - Drop to 0.0001 (0.01x) at step 600,000

    Args:
        optimizer (Optimizer): PyTorch optimizer.
        last_epoch (int): The index of last epoch. Defaults to -1.

    Returns:
        LambdaLR: PyTorch LambdaLR learning rate scheduler.
    """

    def lr_lambda(step: int) -> float:
        # 1. Warmup for the first 1000 steps
        if step < 1000:
            # Scale linearly from 0.001 to 1.0
            return 0.001 + (1.0 - 0.001) * (float(step) / 999.0) if step > 0 else 0.001

        # 2. Step schedule after warmup
        if step < 400000:
            return 1.0
        elif step < 600000:
            return 0.1  # 0.1 * 0.01 = 0.001
        else:
            return 0.01  # 0.01 * 0.01 = 0.0001

    return LambdaLR(optimizer, lr_lambda, last_epoch=last_epoch)
