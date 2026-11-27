"""Shared data structures and base classes (trimmed from reconstruction/pipeline/base.py)."""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class DetectionResult:
    """Output of the detection stage."""
    phase_map:  np.ndarray   # (H, W) int, 0..n_phases-1
    n_phases:   int
    confidence: np.ndarray   # (H, W) float32, 0..1


class BasePreprocessor(ABC):
    """Denoise / enhance image before detection."""

    @abstractmethod
    def run(self, image: np.ndarray) -> np.ndarray:
        """(H, W) uint8 → (H, W) uint8"""


class BaseDetector(ABC):
    """Pixel-level phase segmentation."""

    @abstractmethod
    def run(self, image: np.ndarray) -> DetectionResult:
        """(H, W) uint8 → DetectionResult"""
