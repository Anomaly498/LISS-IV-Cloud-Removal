"""On-demand synthetic cloudy/clean image pairs."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.data.clouds import make_synthetic_clouds

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def find_clean_images(data_dir: str | Path) -> list[Path]:
    """Recursively find supported image files under ``data_dir``."""
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {root}")
    return sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image, dtype=np.float32) / 255.0
    if array.ndim == 2:
        array = array[..., None]
    return torch.from_numpy(array.copy()).permute(2, 0, 1)


class SyntheticCloudDataset(Dataset):
    """Read clean images and synthesize a new cloudy pair when requested."""

    def __init__(
        self,
        image_paths: Iterable[str | Path],
        image_size: int = 128,
        seed: int = 0,
        fixed_corruption: bool = False,
    ) -> None:
        self.image_paths = [Path(path) for path in image_paths]
        self.image_size = image_size
        self.seed = seed
        self.fixed_corruption = fixed_corruption
        if image_size < 32 or image_size % 16 != 0:
            raise ValueError("image_size must be at least 32 and divisible by 16")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        path = self.image_paths[index]
        with Image.open(path) as image:
            clean = image.convert("RGB").resize(
                (self.image_size, self.image_size), Image.Resampling.BICUBIC
            )

        rng = np.random.default_rng(self.seed + index) if self.fixed_corruption else None
        cloudy, mask, target = make_synthetic_clouds(clean, rng=rng)
        return {
            "cloudy": pil_to_tensor(cloudy),
            "mask": pil_to_tensor(mask),
            "target": pil_to_tensor(target),
        }
