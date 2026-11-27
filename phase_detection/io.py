"""Image loading. Detectors and NLM expect (H, W) uint8."""

from __future__ import annotations
from pathlib import Path

import numpy as np
import tifffile


def load_image(path: Path, crop_bar: bool = False) -> np.ndarray:
    path = Path(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        image = tifffile.imread(str(path))
    else:
        from PIL import Image
        image = np.array(Image.open(str(path)).convert("L"))
    if image.ndim == 3:
        image = image[..., 0]
    if crop_bar:
        image = crop_databar(image)
    return to_uint8(image)


def crop_databar(image: np.ndarray, min_dark_fraction: float = 0.5) -> np.ndarray:
    """
    Remove the SEM info bar (black strip with scale bar / HV / WD text) at the bottom.

    The bar starts at the first row where most pixels sit at the image minimum.
    One extra row is dropped because the first bar row is anti-aliased with the image.
    Images without a bar are returned unchanged.
    """
    floor = np.percentile(image, 1)
    dark_rows = np.where((image <= floor).mean(axis=1) > min_dark_fraction)[0]
    dark_rows = dark_rows[dark_rows > image.shape[0] // 2]   # bar is in the lower half
    if len(dark_rows) == 0:
        return image
    return image[: max(dark_rows[0] - 1, 1)]


def to_uint8(image: np.ndarray, low: float = 0.5, high: float = 99.5) -> np.ndarray:
    """Percentile-stretch non-uint8 images (e.g. the 16-bit real SEM tiffs) to uint8."""
    if image.dtype == np.uint8:
        return image
    lo, hi = np.percentile(image, [low, high])
    scaled = (image.astype(np.float32) - lo) / max(hi - lo, 1e-6)
    return (np.clip(scaled, 0, 1) * 255).astype(np.uint8)
