"""Model architecture entry points."""

from .cnn import CnnClassifier
from .fcnn import FcnnClassifier

__all__ = ["CnnClassifier", "FcnnClassifier"]
