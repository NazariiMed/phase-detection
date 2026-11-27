"""
GMMDetector

Gaussian Mixture Model with automatic phase count selection via BIC.
Each pixel is assigned to the most probable phase; confidence = that probability.
A spatial smoothing pass handles blurry boundaries and gradient edges.

Steps:
  1. Fit GMMs with n_components = 1..max_phases
  2. Select n_phases = argmin(BIC) — penalises model complexity
  3. Compute per-pixel posterior P(phase | intensity)
  4. Spatially smooth probabilities with a small Gaussian kernel
     (handles gradients at grain boundaries)
  5. Assign each pixel to argmax phase; confidence = max probability

Best for: all types where phases have distinct intensity distributions.
"""

from __future__ import annotations
import logging

import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.mixture import GaussianMixture

from .base import BaseDetector, DetectionResult

log = logging.getLogger(__name__)


class GMMDetector(BaseDetector):
    """
    Parameters
    ----------
    max_phases : int
        Maximum number of phases to consider (BIC selects the best).
    min_phases : int
        Minimum number of phases (default 2).
    spatial_sigma : float
        Gaussian smoothing sigma applied to probability maps before argmax.
        Larger = more spatial context, softer boundaries. 0 = no smoothing.
    n_init : int
        Number of GMM initialisations (higher = more robust, slower).
    """

    def __init__(self, max_phases: int = 5, min_phases: int = 2,
                 spatial_sigma: float = 2.0, n_init: int = 3):
        self.max_phases = max_phases
        self.min_phases = min_phases
        self.spatial_sigma = spatial_sigma
        self.n_init = n_init

    def run(self, image: np.ndarray) -> DetectionResult:
        if image.ndim != 2:
            raise ValueError("GMMDetector expects a 2-D greyscale array")

        pixels = image.ravel().astype(np.float32).reshape(-1, 1)

        # --- step 1 & 2: fit GMMs, select n_phases via BIC ---------------
        best_bic = np.inf
        best_gmm = None
        best_n = self.min_phases

        for n in range(self.min_phases, self.max_phases + 1):
            gmm = GaussianMixture(n_components=n, covariance_type="full",
                                  n_init=self.n_init, random_state=42)
            gmm.fit(pixels)
            bic = gmm.bic(pixels)
            log.debug("  n_phases=%d  BIC=%.1f", n, bic)
            if bic < best_bic:
                best_bic = bic
                best_gmm = gmm
                best_n = n

        log.info("GMMDetector: selected n_phases=%d  (BIC=%.1f)", best_n, best_bic)

        # sort components by mean intensity so label 0 = darkest phase
        order = np.argsort(best_gmm.means_.ravel())
        inv_order = np.argsort(order)

        # --- step 3: per-pixel posteriors ---------------------------------
        log.info("GMMDetector: computing posteriors ...")
        probs = best_gmm.predict_proba(pixels)      # (H*W, n_phases)
        probs = probs[:, order]                      # reorder darkest-first
        probs = probs.reshape(image.shape[0], image.shape[1], best_n)

        # --- step 4: spatial smoothing ------------------------------------
        if self.spatial_sigma > 0:
            smoothed = np.stack([
                gaussian_filter(probs[..., k], sigma=self.spatial_sigma)
                for k in range(best_n)
            ], axis=-1)
            # re-normalise after smoothing
            smoothed = smoothed / (smoothed.sum(axis=-1, keepdims=True) + 1e-10)
        else:
            smoothed = probs

        # --- step 5: assign phases & confidence ---------------------------
        phase_map = np.argmax(smoothed, axis=-1).astype(np.int32)
        confidence = np.max(smoothed, axis=-1).astype(np.float32)

        unique, counts = np.unique(phase_map, return_counts=True)
        for u, c in zip(unique, counts):
            log.info("  phase %d: %.1f%% of pixels  (mean confidence %.2f)",
                     u, 100 * c / image.size,
                     confidence[phase_map == u].mean())

        return DetectionResult(
            phase_map=phase_map,
            n_phases=best_n,
            confidence=confidence,
        )
