"""Financial XAI-Units foundation package."""

from .representation import (
    LogReturnSeries,
    RepresentationBundle,
    haar_mra,
    robust_scale,
    stylized_facts,
)

__all__ = [
    "LogReturnSeries",
    "RepresentationBundle",
    "haar_mra",
    "robust_scale",
    "stylized_facts",
]

__version__ = "0.1.0"
