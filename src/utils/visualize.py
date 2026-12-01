"""Four-panel RGB reconstruction visualization."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import torch


def _rgb(tensor: torch.Tensor):
    return tensor.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()


def save_reconstruction_figure(
    clean: torch.Tensor,
    cloudy: torch.Tensor,
    mask: torch.Tensor,
    reconstructed: torch.Tensor,
    output_path: str | Path,
    show: bool = True,
) -> None:
    """Save and optionally display clean/cloudy/mask/reconstruction panels."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    panels = (
        ("Clean image", _rgb(clean), None),
        ("Cloudy image", _rgb(cloudy), None),
        ("Cloud mask", mask.detach().cpu().squeeze().numpy(), "gray"),
        ("Reconstruction", _rgb(reconstructed), None),
    )
    for axis, (title, image, cmap) in zip(axes, panels):
        axis.imshow(image, cmap=cmap, vmin=0, vmax=1 if cmap else None)
        axis.set_title(title)
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
