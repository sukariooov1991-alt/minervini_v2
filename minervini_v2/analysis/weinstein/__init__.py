"""Weinstein's four weekly stages, separate from Minervini's Trend Template."""

from .classifier import analyze_weinstein_stages
from .stage1 import detect_weinstein_stage1
from .stage2 import detect_weinstein_stage2
from .stage3 import detect_weinstein_stage3
from .stage4 import detect_weinstein_stage4

__all__ = [
    "analyze_weinstein_stages",
    "detect_weinstein_stage1",
    "detect_weinstein_stage2",
    "detect_weinstein_stage3",
    "detect_weinstein_stage4",
]
