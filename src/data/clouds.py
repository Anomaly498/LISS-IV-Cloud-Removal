"""Synthetic cloud corruption for clean RGB images."""

from __future__ import annotations

from typing import Optional

import numpy as np
from PIL import Image, ImageFilter


def make_synthetic_clouds(
    clean_image: Image.Image,
    rng: Optional[np.random.Generator] = None,
) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Return ``(cloudy_rgb, cloud_mask_l, clean_rgb)`` images.

    The mask is a soft opacity map: black means clear and white means fully
    replaced by the synthetic cloud color. This is a visual training aid, not
    a physical cloud or sensor model.
    """
    rng = rng or np.random.default_rng()
    clean = clean_image.convert("RGB")
    width, height = clean.size
    if width < 2 or height < 2:
        raise ValueError("clean_image must be at least 2 by 2 pixels")

    # A blurred random field provides irregular, connected cloud shapes.
    small_w = max(2, width // int(rng.integers(10, 19)))
    small_h = max(2, height // int(rng.integers(10, 19)))
    field = rng.integers(0, 256, size=(small_h, small_w), dtype=np.uint8)
    field_image = Image.fromarray(field, mode="L").resize((width, height), Image.Resampling.BICUBIC)
    field_image = field_image.filter(ImageFilter.GaussianBlur(radius=max(1.0, min(width, height) / 45)))
    field_array = np.asarray(field_image, dtype=np.float32) / 255.0

    threshold = float(rng.uniform(0.48, 0.65))
    cloud = np.clip((field_array - threshold) / max(0.02, 1.0 - threshold), 0.0, 1.0)
    cloud = np.power(cloud, float(rng.uniform(0.65, 1.15)))
    opacity = cloud * float(rng.uniform(0.55, 0.9))

    clean_array = np.asarray(clean, dtype=np.float32) / 255.0
    tint = np.array([1.0, 0.99, 0.96], dtype=np.float32) * float(rng.uniform(0.88, 1.0))
    cloudy_array = clean_array * (1.0 - opacity[..., None]) + tint * opacity[..., None]
    cloudy = Image.fromarray(np.uint8(np.clip(cloudy_array * 255.0, 0, 255)), mode="RGB")
    mask = Image.fromarray(np.uint8(np.clip(opacity * 255.0, 0, 255)), mode="L")
    return cloudy, mask, clean.copy()
