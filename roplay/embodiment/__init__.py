"""Robot-specific facts (profiles) and end-effector adapters."""

from roplay.embodiment.end_effector import EndEffector, ParallelGripper, make_end_effector
from roplay.embodiment.profile import EmbodimentProfile, load_profile

__all__ = ["EmbodimentProfile", "EndEffector", "ParallelGripper", "load_profile", "make_end_effector"]
