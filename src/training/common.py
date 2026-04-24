from typing import Tuple

import torch


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def example_batch(batch_size: int = 32) -> Tuple[torch.Tensor, torch.Tensor]:
    x = torch.randn(batch_size, 3, 32, 32)
    y = torch.randint(0, 10, (batch_size,))
    return x, y
