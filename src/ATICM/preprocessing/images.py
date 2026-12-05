"""Decoding of source rasters into the 8-bit RGB images consumed by ATICM."""

from __future__ import annotations

import numpy as np
from PIL import Image

_SIXTEEN_BIT_MAX = 65535


def _stretch(values: np.ndarray, low: float, high: float) -> np.ndarray:
    if high <= low:
        return np.zeros(values.shape, dtype=np.float64)
    return (values - low) / (high - low)


def to_rgb(image: Image.Image) -> Image.Image:
    """Convert any PIL image to 8-bit RGB without saturating high-bit-depth data.

    ``Image.convert("RGB")`` clips 16-bit and 32-bit pixel values at 255, which
    turns most scientific TIFF/PNG imagery almost entirely white. Non-negative
    integer data up to 16 bits is scaled from the full 16-bit range, and float
    data in [0, 1] is treated as reflectance, so relative brightness between
    images is preserved. Anything else is min-max stretched per image.
    """

    if not (image.mode.startswith("I") or image.mode == "F"):
        return image.convert("RGB")

    values = np.asarray(image).astype(np.float64)
    if values.ndim != 2:
        raise ValueError(f"Unsupported multi-channel high-bit-depth image mode: {image.mode}")
    finite = np.isfinite(values)
    if not finite.any():
        return Image.new("RGB", image.size)
    # Missing (NaN/inf) pixels are excluded from the range and rendered black.
    low, high = float(values[finite].min()), float(values[finite].max())
    if image.mode == "F" and low >= 0.0 and high <= 1.0:
        scaled = values
    elif image.mode != "F" and low >= 0 and high <= _SIXTEEN_BIT_MAX:
        scaled = values / _SIXTEEN_BIT_MAX
    else:
        scaled = _stretch(values, low, high)
    scaled = np.where(finite, scaled, 0.0)
    grayscale = np.clip(np.rint(scaled * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(grayscale, mode="L").convert("RGB")
