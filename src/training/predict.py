"""Reconstruct a synthetic cloudy RGB image and visualize the result."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data.clouds import make_synthetic_clouds
from src.data.dataset import pil_to_tensor
from src.models.unet import UNetReconstructor
from src.utils.visualize import save_reconstruction_figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="Clean RGB source image")
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/checkpoints/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("outputs/reconstructions/result.png"))
    parser.add_argument("--seed", type=int, default=123, help="Seed for repeatable synthetic cloud generation")
    parser.add_argument("--no-show", action="store_true", help="Save the figure without opening a window")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this PyTorch environment.")
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = UNetReconstructor(base_channels=checkpoint.get("base_channels", 16)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    image_size = checkpoint.get("image_size", 128)
    with Image.open(args.image) as image:
        clean = image.convert("RGB").resize((image_size, image_size), Image.Resampling.BICUBIC)
    cloudy_image, mask_image, target_image = make_synthetic_clouds(
        clean, rng=np.random.default_rng(args.seed)
    )
    cloudy = pil_to_tensor(cloudy_image)
    with torch.no_grad():
        reconstruction = model(cloudy.unsqueeze(0).to(device))[0].cpu()
    save_reconstruction_figure(
        pil_to_tensor(target_image),
        cloudy,
        pil_to_tensor(mask_image),
        reconstruction,
        args.output,
        show=not args.no_show,
    )
    print(f"Saved four-panel visualization: {args.output}")


if __name__ == "__main__":
    main()
