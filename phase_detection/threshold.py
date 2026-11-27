"""
ThresholdDetector

Multi-Otsu threshold → pixel-level phase map.
Fast deterministic alternative to GMMDetector.
Number of phases is set explicitly (not inferred from data).

Output is a DetectionResult — same interface as GMMDetector.
Confidence = 1.0 for pixels far from boundaries, lower near thresholds.
"""

from __future__ import annotations
import logging

import numpy as np
from skimage.filters import threshold_multiotsu, threshold_otsu

from .base import BaseDetector, DetectionResult

log = logging.getLogger(__name__)


class ThresholdDetector(BaseDetector):
    """
    Parameters
    ----------
    n_phases : int
        Number of distinct intensity classes (≥ 2).
    """

    def __init__(self, n_phases: int = 2):
        self.n_phases = n_phases

    def run(self, image: np.ndarray) -> DetectionResult:
        if image.ndim != 2:
            raise ValueError("ThresholdDetector expects a 2-D greyscale array")

        try:
            thresholds = threshold_multiotsu(image, classes=self.n_phases)
        except Exception:
            thresholds = [threshold_otsu(image)]

        phase_map = np.digitize(image, thresholds).astype(np.int32)

        # confidence: distance from nearest threshold, normalised to [0, 1]
        boundaries = np.array([0, *thresholds, 255], dtype=np.float32)
        dist = np.min(np.abs(image[..., None].astype(np.float32) -
                             boundaries[None, None, :]), axis=-1)
        max_dist = np.max(dist) + 1e-6
        confidence = (dist / max_dist).astype(np.float32)

        unique, counts = np.unique(phase_map, return_counts=True)
        for u, c in zip(unique, counts):
            log.info("  phase %d: %.1f%% of pixels", u, 100 * c / image.size)

        log.info("ThresholdDetector: %d phases", self.n_phases)
        return DetectionResult(phase_map=phase_map, n_phases=self.n_phases,
                               confidence=confidence)
