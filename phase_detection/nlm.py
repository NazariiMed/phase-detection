"""
Non-local means denoising.

Best for microscopy: removes intra-phase noise while keeping phase
boundaries sharp. Slower than bilateral/TV but highest quality.

Parameters
----------
h : float
    Filter strength. Higher = more smoothing, more detail loss.
    Typical range 3–15 for uint8 images.
patch_size : int
    Size of patches used for comparison (odd number).
patch_distance : int
    Max distance to search for similar patches.
fast_mode : bool
    Slightly lower quality but ~5x faster.
"""

from __future__ import annotations
import logging
import numpy as np
from skimage.restoration import denoise_nl_means, estimate_sigma
from .base import BasePreprocessor

log = logging.getLogger(__name__)


class NLMPreprocessor(BasePreprocessor):
    def __init__(self, h: float | None = None, patch_size: int = 7,
                 patch_distance: int = 11, fast_mode: bool = True):
        self.h = h
        self.patch_size = patch_size
        self.patch_distance = patch_distance
        self.fast_mode = fast_mode

    def run(self, image: np.ndarray) -> np.ndarray:
        img_f = image.astype(np.float32) / 255.0
        h = self.h
        if h is None:
            sigma = estimate_sigma(img_f)
            h = 1.15 * sigma
            log.info("NLM: estimated sigma=%.4f  h=%.4f", sigma, h)
        else:
            log.info("NLM: h=%.4f", h)

        denoised = denoise_nl_means(
            img_f, h=h,
            patch_size=self.patch_size,
            patch_distance=self.patch_distance,
            fast_mode=self.fast_mode,
        )
        return (np.clip(denoised, 0, 1) * 255).astype(np.uint8)
