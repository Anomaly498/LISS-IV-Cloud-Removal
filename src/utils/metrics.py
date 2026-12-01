"""Simple image reconstruction metrics for tensors in ``[0, 1]``."""

from __future__ import annotations

import torch


def mae(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean absolute error across all pixels and channels."""
    return torch.mean(torch.abs(prediction - target))


def psnr(prediction: torch.Tensor, target: torch.Tensor, max_value: float = 1.0) -> torch.Tensor:
    """Peak signal-to-noise ratio in dB for images scaled to ``[0, 1]``."""
    mse = torch.mean((prediction - target) ** 2)
    if mse.item() == 0:
        return torch.tensor(float("inf"), device=mse.device)
    return 10.0 * torch.log10(torch.tensor(max_value**2, device=mse.device) / mse)
