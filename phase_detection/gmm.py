"""
GMMDetector

Gaussian Mixture Model on pixel intensities. Each pixel is assigned to the most
probable phase; confidence = that probability. A spatial smoothing pass handles
blurry boundaries and gradient edges.

BIC chooses how many Gaussians describe the histogram, which is not the number
of phases: with ~10^5+ pixels it always adds components for skewed peaks,
noise tails and boundary (mixed) pixels. So the components are grouped into
phases afterwards — one phase per prominent mode of the fitted density.

Steps:
  1. Fit GMMs with n_components = min_phases..max_components on a random
     pixel subsample; keep argmin(BIC)
  2. Find the modes of the fitted mixture density; merge neighbouring modes
     whose separating valley is shallower than `prominence` × the lower peak
  3. Assign each component to the mode basin it lies in -> phases
     (clamped to min_phases..max_phases)
  4. Per-pixel posterior P(phase | intensity) = sum over its components
  5. Spatially smooth probabilities with a small Gaussian kernel
  6. Assign each pixel to argmax phase; confidence = max probability

If min_phases == max_phases the phase count is fixed and steps 1–3 reduce to
a single GMM with that many components (use this when the count is known).

Best for: all types where phases have distinct intensity distributions.
Limitation: a phase that shows up only as a shoulder of a neighbouring peak
(not as its own peak) is not counted — fix the phase count instead.
"""

from __future__ import annotations
import logging

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.stats import norm
from sklearn.mixture import GaussianMixture

from .base import BaseDetector, DetectionResult

log = logging.getLogger(__name__)


class GMMDetector(BaseDetector):
    """
    Parameters
    ----------
    max_phases : int
        Maximum number of phases returned.
    min_phases : int
        Minimum number of phases (default 2). Set min_phases == max_phases to
        fix the phase count and skip automatic selection.
    spatial_sigma : float
        Gaussian smoothing sigma applied to probability maps before argmax.
        Larger = more spatial context, softer boundaries. 0 = no smoothing.
    n_init : int
        Number of GMM initialisations (higher = more robust, slower).
    max_components : int
        Largest mixture tried by BIC. Components ≠ phases, so this should be
        above max_phases.
    prominence : float
        Two neighbouring density modes stay separate phases only if the valley
        between them is below `prominence` × the lower of the two peaks.
        Higher = more phases kept.
    sample_size : int
        Pixels used for fitting (posteriors are always computed on all pixels).
    reg_covar : float
        Variance floor in grey levels². Stops zero-width components on the
        flat regions that denoising produces.
    """

    def __init__(self, max_phases: int = 5, min_phases: int = 2,
                 spatial_sigma: float = 2.0, n_init: int = 3,
                 max_components: int = 6, prominence: float = 0.7,
                 sample_size: int = 50_000, reg_covar: float = 4.0):
        self.max_phases = max_phases
        self.min_phases = min_phases
        self.spatial_sigma = spatial_sigma
        self.n_init = n_init
        self.max_components = max(max_components, max_phases)
        self.prominence = prominence
        self.sample_size = sample_size
        self.reg_covar = reg_covar

    def run(self, image: np.ndarray) -> DetectionResult:
        if image.ndim != 2:
            raise ValueError("GMMDetector expects a 2-D greyscale array")

        pixels = image.ravel().astype(np.float32).reshape(-1, 1)
        rng = np.random.default_rng(42)
        sample = pixels[rng.choice(len(pixels), min(self.sample_size, len(pixels)),
                                   replace=False)]

        # --- step 1: fit GMMs, select n_components via BIC ----------------
        if self.min_phases == self.max_phases:
            gmm = self._fit(sample, self.min_phases)
            groups = [[k] for k in np.argsort(gmm.means_.ravel())]
        else:
            gmm = min((self._fit(sample, n)
                       for n in range(self.min_phases, self.max_components + 1)),
                      key=lambda g: g.bic(sample))
            log.info("GMMDetector: BIC selected %d components", gmm.n_components)
            # --- steps 2 & 3: components -> phases by density modes -------
            groups = self._group_by_modes(gmm)
            if len(groups) < self.min_phases:
                log.info("GMMDetector: %d modes < min_phases, fitting %d components",
                         len(groups), self.min_phases)
                gmm = self._fit(sample, self.min_phases)
                groups = [[k] for k in np.argsort(gmm.means_.ravel())]
        n_phases = len(groups)
        log.info("GMMDetector: n_phases=%d  (phase means %s)", n_phases,
                 [round(float(np.average(gmm.means_.ravel()[g], weights=gmm.weights_[g])))
                  for g in groups])

        # --- step 4: per-pixel posteriors, darkest phase first ------------
        log.info("GMMDetector: computing posteriors ...")
        comp_probs = gmm.predict_proba(pixels)                  # (H*W, n_components)
        probs = np.stack([comp_probs[:, g].sum(axis=1) for g in groups], axis=-1)
        probs = probs.reshape(image.shape[0], image.shape[1], n_phases)

        # --- step 5: spatial smoothing ------------------------------------
        if self.spatial_sigma > 0:
            smoothed = np.stack([
                gaussian_filter(probs[..., k], sigma=self.spatial_sigma)
                for k in range(n_phases)
            ], axis=-1)
            # re-normalise after smoothing
            smoothed = smoothed / (smoothed.sum(axis=-1, keepdims=True) + 1e-10)
        else:
            smoothed = probs

        # --- step 6: assign phases & confidence ---------------------------
        phase_map = np.argmax(smoothed, axis=-1).astype(np.int32)
        confidence = np.max(smoothed, axis=-1).astype(np.float32)

        unique, counts = np.unique(phase_map, return_counts=True)
        for u, c in zip(unique, counts):
            log.info("  phase %d: %.1f%% of pixels  (mean confidence %.2f)",
                     u, 100 * c / image.size,
                     confidence[phase_map == u].mean())

        return DetectionResult(
            phase_map=phase_map,
            n_phases=n_phases,
            confidence=confidence,
        )

    def _fit(self, x: np.ndarray, n: int) -> GaussianMixture:
        return GaussianMixture(n_components=n, covariance_type="full",
                               n_init=self.n_init, reg_covar=self.reg_covar,
                               random_state=42).fit(x)

    def _group_by_modes(self, gmm: GaussianMixture) -> list[list[int]]:
        """Group mixture components into phases, one per prominent density mode."""
        means = gmm.means_.ravel()
        sds = np.sqrt(gmm.covariances_.ravel())
        grid = np.linspace(min(means.min() - 3 * sds.max(), 0),
                           max(means.max() + 3 * sds.max(), 255), 2048)
        pdf = (gmm.weights_ * norm.pdf(grid[:, None], means, sds)).sum(axis=1)

        peaks = [i for i in range(len(grid))
                 if (i == 0 or pdf[i] >= pdf[i - 1])
                 and (i == len(grid) - 1 or pdf[i] > pdf[i + 1])]

        # merge the shallowest pair of neighbouring modes until all are prominent
        def depth_ratios():
            return [pdf[a:b + 1].min() / min(pdf[a], pdf[b])
                    for a, b in zip(peaks, peaks[1:])]

        while len(peaks) > self.min_phases:
            ratios = depth_ratios()
            j = int(np.argmax(ratios))
            if ratios[j] < self.prominence and len(peaks) <= self.max_phases:
                break
            del peaks[j if pdf[peaks[j]] < pdf[peaks[j + 1]] else j + 1]

        # basins are split at the density minimum between neighbouring modes
        cuts = [grid[a + np.argmin(pdf[a:b + 1])] for a, b in zip(peaks, peaks[1:])]
        basin = np.searchsorted(cuts, means)
        return [list(np.where(basin == k)[0]) for k in range(len(peaks))
                if np.any(basin == k)]
