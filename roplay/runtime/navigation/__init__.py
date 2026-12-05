"""Navigation on top of the base: LiDAR docking at tables and the obstacle stop."""

from roplay.runtime.navigation.dock import DockResult, EdgeFit, fit_edge, scan_dock
from roplay.runtime.navigation.watch import ObstacleWatch, stopping_distance, strip_distance, travel_to_contact

__all__ = ["DockResult", "EdgeFit", "ObstacleWatch", "fit_edge", "scan_dock", "stopping_distance", "strip_distance",
           "travel_to_contact"]
