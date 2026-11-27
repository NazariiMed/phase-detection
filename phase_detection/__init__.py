from .base import DetectionResult
from .gmm import GMMDetector
from .threshold import ThresholdDetector
from .nlm import NLMPreprocessor
from .io import load_image, to_uint8

REGISTRY = {
    "gmm":       GMMDetector,
    "threshold": ThresholdDetector,
}


def build(name: str, **kwargs):
    if name not in REGISTRY:
        raise ValueError(f"Unknown detector {name!r}. Choose from {list(REGISTRY)}")
    return REGISTRY[name](**kwargs)
