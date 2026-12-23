import logging
import threading
from typing import Dict, Optional, Tuple

import py_trees

from behaviors import *

logger = logging.getLogger(__name__)

class Navigator():
    def __init__(self, worldstate=None):
        logger.info("Initializing Navigator.")
        self._lock = threading.Lock()
        self.active_tree = None
        self.blocked_by_obstacle = False
        self.target_heading = 0.0
        self.target_heading_tol = 5
        self.target_angular_velocity = 0.0
        self.target_angular_velocity_tol = 0
        self.target_distance_cm = None
        self.target_linear_velocity = 0.0
        self.target_linear_velocity_tol = 0
        self.worldstate = worldstate
    
    def set_target_heading(self, heading):
        normalized = float(heading) % 360.0
        with self._lock:
            logger.debug(f"Setting target heading {heading}")
            self.target_heading = normalized
    
    def set_target_angular_velocity(self, velocity):
        with self._lock:
            logger.debug(f"Setting target angular velocity {velocity}")
            self.target_angular_velocity = velocity
    
    def set_target_distance_cm(self, distance):
        with self._lock:
            logger.debug(f"Setting target distance {distance}")
            self.target_distance_cm = distance
    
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
    
    def create_tree(self, behavior="IDLE"):
        """Given a current world state, grow a tree."""
        with self._lock:
            if behavior == "DRIVING":
                self.worldstate.update_behavior("DRIVING")
                if self.target_distance_cm:
                    handle_obstacle = HandleObstacle("HandleObstacle", self.worldstate, avoid=False)
                    drive = Drive("Drive", self.worldstate, distance=self.target_distance_cm, velocity=self.target_linear_velocity)
                    drive_seq = py_trees.composites.Sequence("DriveSequence", memory=False)
                    drive_seq.add_children([handle_obstacle, drive])
                    root = py_trees.decorators.OneShot(
                        name="DriveOnce",
                        child=drive_seq,
                        policy=py_trees.common.OneShotPolicy.ON_COMPLETION,
                    )
                else:
                    handle_obstacle = HandleObstacle("HandleObstacle", self.worldstate)
                    drive = Drive("Drive", self.worldstate, velocity=self.target_linear_velocity)
                    root = py_trees.composites.Sequence("DriveSequence", memory=False)
                    root.add_children([handle_obstacle, drive])
                behaviour_tree = py_trees.trees.BehaviourTree(root=root)
            elif behavior == "TURNING":
                self.worldstate.update_behavior("TURNING")
                turn_to_heading = TurnToHeading("TurnToHeading", self.worldstate, self.target_heading, self.target_heading_tol)
                timer = py_trees.decorators.Timeout(name="TurnTimer", child=turn_to_heading, duration=5.0)
                turn_or_timeout = py_trees.decorators.FailureIsSuccess(name="TurnOrTimeout", child=timer)
                set_idle = SetBehavior("SetIdle", self.worldstate, "IDLE")
                turn_seq = py_trees.composites.Sequence("TurnSequence", memory=True)
                turn_seq.add_children([turn_or_timeout, set_idle])
                root = py_trees.decorators.OneShot(
                    name="TurnOnce",
                    child=turn_seq,
                    policy=py_trees.common.OneShotPolicy.ON_COMPLETION,
                )
                behaviour_tree = py_trees.trees.BehaviourTree(root=root)
            elif behavior == "IDLE":
                self.worldstate.update_behavior("IDLE")
                root = py_trees.composites.Selector("Idle", memory=False)
                stop = Stop("Stop")
                root.add_children([stop])
                behaviour_tree = py_trees.trees.BehaviourTree(root=root)
            return behaviour_tree
    
    def set_tree(self, tree):
        """ Set the current behavior tree """
        with self._lock:
            if self.active_tree:
                # We already have a tree. If this tree is running, terminate it
                root_status = self.active_tree.root.status
                if root_status == py_trees.common.Status.RUNNING:
                    self.active_tree.root.stop(py_trees.common.Status.INVALID)
            self.active_tree = tree
            return True
    
    def compute_velocity(self):
        """ Tick the current behavior tree """
        linear_cm_s = 0.0
        angular_deg_s = 0.0
        
        with self._lock:
            if not self.active_tree:
                return (0.0, 0.0)
            
            self.active_tree.tick()
            
            status = self.active_tree.root.status
            if status != py_trees.common.Status.RUNNING:
                tip = self.active_tree.tip()
                tip_name = tip.name if tip else None
                reason = tip.feedback_message if tip else ""
                if status == py_trees.common.Status.FAILURE:
                    logger.warning("Navigation failed at %s: %s", tip_name, reason)
                else:
                    logger.info("Navigation completed at %s: %s", tip_name, reason)
                # Clear targets and return to IDLE without calling set_tree/create_tree
                # (self._lock is a non-reentrant threading.Lock).
                self.active_tree = None
                self.target_linear_velocity = 0.0
                self.target_angular_velocity = 0.0
                self.target_distance_cm = None
                if self.worldstate is not None:
                    self.worldstate.update_behavior("IDLE")
                return (0.0, 0.0)
            
            # We're running. Get the velocity information from the tree
            (linear_cm_s, angular_deg_s) = self.active_tree.root.command_velocity
        return (linear_cm_s, angular_deg_s)
