"""Camera Health Monitor: detect when a camera can't see, and why."""
from .degradations import CAUSES, DEGRADATIONS, apply_degradation
from .monitor import CameraHealthMonitor, MonitorConfig

__version__ = "1.0.0"
__all__ = ["CAUSES", "DEGRADATIONS", "apply_degradation", "CameraHealthMonitor", "MonitorConfig"]
