"""
GMMDetector

Gaussian Mixture Model on pixel intensities. Each pixel is assigned to the most
probable phase; confidence = that probability. A spatial smoothing pass handles
blurry boundaries and gradient edges.

Two modes:

  fixed (n_phases=k)  — fit one GMM with k components, one component per phase.
                        Use this whenever the number of phases is known.
  auto (n_phases=None) — BIC picks the number of Gaussian *components*; components
                        are then grouped into phases, one per prominent mode of
                        the fitted density. BIC alone over-counts (with ~10^5
                        pixels it adds components for skewed peaks, noise tails
                        and boundary pixels), hence the grouping step.
                        A phase that is only a shoulder of a neighbouring peak
                        is not counted — prefer fixed mode when you can.

Steps:
  1. Fit the GMM on a random pixel subsample (fixed seed)
  2. Per-pixel posterior P(phase | intensity), labels sorted darkest-first
  3. Spatially smooth probabilities with a small Gaussian kernel
  4. Assign each pixel to argmax phase; confidence = max probability
"""

from __future__ import annotations
import logging
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.stats import norm
from sklearn.mixture import GaussianMixture

log = logging.getLogger(__name__)


@dataclass
class DetectionResult:
    phase_map:  np.ndarray   # (H, W) int, 0..n_phases-1, 0 = darkest
    n_phases:   int
    confidence: np.ndarray   # (H, W) float32, 0..1


class GMMDetector:
    """
    Parameters
    ----------
    n_phases : int or None
        Number of phases. None = choose automatically.
    spatial_sigma : float
        Gaussian smoothing sigma applied to probability maps before argmax.
        Larger = more spatial context, softer boundaries. 0 = no smoothing.
    n_init : int
        Number of GMM initialisations (higher = more robust, slower).
    sample_size : int
        Pixels used for fitting (posteriors are always computed on all pixels).
    reg_covar : float
        Variance floor in grey levels². Stops zero-width components on the
        flat regions that denoising produces.
    max_components : int
        Auto mode: largest mixture tried by BIC.
    prominence : float
        Auto mode: two neighbouring density modes stay separate phases only if
        the valley between them is below `prominence` × the lower peak.
    """

    def __init__(self, n_phases: int | None = None, spatial_sigma: float = 2.0,
                 n_init: int = 3, sample_size: int = 50_000, reg_covar: float = 4.0,
                 max_components: int = 6, prominence: float = 0.7):
        self.n_phases = n_phases
        self.spatial_sigma = spatial_sigma
        self.n_init = n_init
        self.sample_size = sample_size
        self.reg_covar = reg_covar
        self.max_components = max_components
        self.prominence = prominence

    def run(self, image: np.ndarray) -> DetectionResult:
        if image.ndim != 2:
            raise ValueError("GMMDetector expects a 2-D greyscale array")

        pixels = image.ravel().astype(np.float32).reshape(-1, 1)
        rng = np.random.default_rng(42)
        sample = pixels[rng.choice(len(pixels), min(self.sample_size, len(pixels)),
                                   replace=False)]

        # --- step 1: fit ---------------------------------------------------
        if self.n_phases is not None:
            gmm = self._fit(sample, self.n_phases)
            groups = [[k] for k in np.argsort(gmm.means_.ravel())]
        else:
            gmm = min((self._fit(sample, n) for n in range(2, self.max_components + 1)),
                      key=lambda g: g.bic(sample))
            groups = self._group_by_modes(gmm)
            log.info("GMMDetector: BIC chose %d components -> %d phases",
                     gmm.n_components, len(groups))
        n_phases = len(groups)

        # --- step 2: per-pixel posteriors, darkest phase first ------------
        comp_probs = gmm.predict_proba(pixels)                  # (H*W, n_components)
        probs = np.stack([comp_probs[:, g].sum(axis=1) for g in groups], axis=-1)
        probs = probs.reshape(image.shape[0], image.shape[1], n_phases)

        # --- step 3: spatial smoothing ------------------------------------
        if self.spatial_sigma > 0:
            probs = np.stack([gaussian_filter(probs[..., k], sigma=self.spatial_sigma)
                              for k in range(n_phases)], axis=-1)
            probs = probs / (probs.sum(axis=-1, keepdims=True) + 1e-10)

        # --- step 4: assign phases & confidence ---------------------------
        return DetectionResult(
            phase_map=np.argmax(probs, axis=-1).astype(np.int32),
            n_phases=n_phases,
            confidence=np.max(probs, axis=-1).astype(np.float32),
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
        while len(peaks) > 1:
            ratios = [pdf[a:b + 1].min() / min(pdf[a], pdf[b])
                      for a, b in zip(peaks, peaks[1:])]
            j = int(np.argmax(ratios))
            if ratios[j] < self.prominence:
                break
            del peaks[j if pdf[peaks[j]] < pdf[peaks[j + 1]] else j + 1]

        # each component joins the mode basin its mean falls in
        cuts = [grid[a + np.argmin(pdf[a:b + 1])] for a, b in zip(peaks, peaks[1:])]
        basin = np.searchsorted(cuts, means)
        return [list(np.where(basin == k)[0]) for k in range(len(peaks))
                if np.any(basin == k)]
