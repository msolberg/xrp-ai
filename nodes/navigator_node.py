import time
import threading
import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

class Navigator():
    def __init__(self):
        logger.info("Initializing Navigator.")
        self._lock = threading.Lock()
        self.blocked_by_obstacle = False
        self.target_heading = 0.0
        self.target_heading_tol = 5
        self.target_angular_velocity = 0.0
        self.target_angular_velocity_tol = 0
        self.target_linear_velocity = 0.0
        self.target_linear_velocity_tol = 0

    def set_target_heading(self, heading):
        normalized = float(heading) % 360.0
        with self._lock:
            logger.debug(f"Setting target heading {heading}")
            self.target_heading = normalized

    def set_target_angular_velocity(self, velocity):
        with self._lock:
            logger.debug(f"Setting target angular velocity {velocity}")
            self.target_angular_velocity = velocity
    
    def set_target_linear_velocity(self, velocity):
        with self._lock:
            logger.debug(f"Setting target linear velocity {velocity}")
            self.target_linear_velocity = velocity

    def get_snapshot(self):
        """Return a thread-safe copy of current navigation targets."""
        with self._lock:
            return {
                "target_heading": self.target_heading,
                "target_heading_tol": self.target_heading_tol,
                "target_angular_velocity": self.target_angular_velocity,
                "target_linear_velocity": self.target_linear_velocity,
            }
    
    def get_blocked_by_obstacle(self):
        with self._lock:
            return self.blocked_by_obstacle

    def set_blocked_by_obstacle(self, blocked):
        with self._lock:
            self.blocked_by_obstacle = blocked
    
