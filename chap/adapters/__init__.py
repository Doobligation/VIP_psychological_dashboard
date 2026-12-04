"""One adapter per team model, all implementing chap.adapters.base.ModelAdapter."""
from .base import ModelAdapter
from .cognitive_load import CognitiveLoadAdapter
from .fatigue import FatigueAdapter
from .frustration import FrustrationAdapter
from .posture import PostureAdapter

__all__ = ["ModelAdapter", "PostureAdapter", "FatigueAdapter", "FrustrationAdapter", "CognitiveLoadAdapter",
           "default_adapters"]


def default_adapters():
    """In alert-priority order: posture, fatigue, stress / frustration, cognitive load."""
    return [PostureAdapter(), FatigueAdapter(), FrustrationAdapter(), CognitiveLoadAdapter()]
