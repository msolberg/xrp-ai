import py_trees
import statistics
from typing import Any
from collections import deque


STOP_DISTANCE = 40.0

def find_root(node: py_trees.behaviour.Behaviour) -> py_trees.behaviour.Behaviour:
    current = node
    while current.parent is not None:
        current = current.parent
    return current

class Drive(py_trees.behaviour.Behaviour):
    def __init__(self, name: str, worldstate, distance=None, tolerance=0.5, velocity=30) -> None:
        super().__init__(name)
        self.worldstate = worldstate
        self.distance = distance
        _, _, odometry, _, _ = self.worldstate.get_snapshot()
        self.start_distance = odometry.total_distance_cm
        if distance:
            self.target_distance = self.start_distance + distance
        else:
            self.target_distance = None
        self.velocity_history = deque(maxlen=30)
        self.distance_history = deque(maxlen=30)
        self.min_stall_samples = 5
        self.min_stall_window_s = 0.5
        self.min_progress_cm = 2.0
        self.tolerance = tolerance
        self.velocity = velocity

    def setup(self, **kwargs: Any) -> None:
        self.logger.debug(f"  {self.name} [Foo::setup()]")

    def initialise(self) -> None:
        self.logger.debug(f"  {self.name} [Foo::initialise()]")
        self.distance_history.clear()
        self.velocity_history.clear()

    def update(self) -> py_trees.common.Status:
        self.logger.debug(f"  {self.name} [Foo::update()]")
        root = find_root(self)
        linear_velocity = 0.0
        _, _, odometry, _, _ = self.worldstate.get_snapshot()
        total_distance_cm = odometry.total_distance_cm

        near_target = (
            self.target_distance is not None
            and abs(self.target_distance - total_distance_cm) < 2.0
        )
        # Check for stall once we have enough real-time odometry samples over >= 0.5s.
        if (
            not near_target
            and len(self.distance_history) >= self.min_stall_samples
            and (self.distance_history[-1][0] - self.distance_history[0][0]) >= self.min_stall_window_s
            and (sum(self.velocity_history) / len(self.velocity_history)) > 10.0
        ):
            if (self.distance_history[-1][1] - self.distance_history[0][1]) < self.min_progress_cm:
                self.feedback_message = "Stalled out."
                root.command_velocity = (0.0, 0.0)
                return py_trees.common.Status.FAILURE
        
        if self.target_distance is not None:
            # We're only traveling so far.
            signed_error = self.target_distance - total_distance_cm
            error_y  = abs(signed_error)
            if error_y <= self.tolerance:
                self.feedback_message = f"Arrived at {self.target_distance}."
                root.command_velocity = (0.0, 0.0)
                return py_trees.common.Status.SUCCESS
            
            if signed_error >= 0.0:
                linear_velocity = self.velocity
            elif signed_error < 0.0:
                linear_velocity = -self.velocity
            
            if error_y < 2.0:
                # Slow down as we get near.
                linear_velocity *= error_y / 2.0
            self.feedback_message = f"Driving to {self.target_distance}."
        else:
            # We're driving until something stops us
            linear_velocity = self.velocity
            self.feedback_message = f"Driving."
        
        root.command_velocity = (linear_velocity, 0.0)
        if odometry.last_update > 0.0:
            self.velocity_history.append(linear_velocity)
            self.distance_history.append((odometry.last_update, total_distance_cm))
        return py_trees.common.Status.RUNNING
    
    def terminate(self, new_status: py_trees.common.Status) -> None:
        self.logger.debug(f"  {self.name} [Foo::terminate().terminate()][{self.status}->{new_status}]")
        find_root(self).command_velocity = (0.0, 0.0)

class HandleObstacle(py_trees.behaviour.Behaviour):
    def __init__(self, name: str, worldstate, avoid=True, distance=40.0, velocity=60.0) -> None:
        super().__init__(name)
        self.worldstate = worldstate
        self.avoid = avoid
        self.distance = distance
        self.recent = deque(maxlen=5)       # not cleared
        self.hysteresis = deque(maxlen=15)  # cleared per turn
        self.velocity = velocity

    def setup(self, **kwargs: Any) -> None:
        self.logger.debug(f"  {self.name} [Foo::setup()]")

    def initialise(self) -> None:
        self.logger.debug(f"  {self.name} [Foo::initialise()]")
        self.hysteresis.clear()
        self.turn_sign = 1
        self.flipped = False

    def update(self) -> py_trees.common.Status:
        self.logger.debug(f"  {self.name} [Foo::update()]")
        root = find_root(self)
        _, perception, _, _, _ = self.worldstate.get_snapshot()
        dist = perception.obstacle_distance_cm
        if dist <= 0 or dist >= 100:
            dist = 100
        self.recent.append(dist) #holds the last five readings
        self.hysteresis.append(dist) #holds the last fifteen for trends
        
        if len(self.recent) < 5:
            # We don't have enough data yet to make a determination
            return py_trees.common.Status.SUCCESS

        readings = list(self.hysteresis)
        new_readings = list(self.recent)
        new_median = statistics.median(new_readings)
        new_avg = sum(new_readings) / len(new_readings)
        
        if new_median > self.distance:
            self.feedback_message = f"Clear."
            return py_trees.common.Status.SUCCESS

        # If we aren't avoiding the obstacle, then just return failure.
        if not self.avoid:
            self.feedback_message = f"Obstacle Encountered."
            root.command_velocity = (0.0, 0.0)
            return py_trees.common.Status.FAILURE

        # We are avoiding the obstacle, so calculate the turn.
        if len(readings) >= 15 and not self.flipped:
            old_avg = sum(readings[:5]) / 5.0
            trend = new_avg - old_avg
            if trend < -2.0:
                self.turn_sign *= -1
                self.flipped = True
                self.hysteresis.clear()
        
        root.command_velocity = (0.0, self.turn_sign * self.velocity)
        self.feedback_message = "Turning to avoid obstacle."
        return py_trees.common.Status.RUNNING
    
    def terminate(self, new_status: py_trees.common.Status) -> None:
        self.logger.debug(f"  {self.name} [Foo::terminate().terminate()][{self.status}->{new_status}]")
        find_root(self).command_velocity = (0.0, 0.0)
    
class TurnToHeading(py_trees.behaviour.Behaviour):
    def __init__(self, name: str, worldstate, heading=None, tolerance=5.0, velocity=120.0) -> None:
        super().__init__(name)
        self.worldstate = worldstate
        self.heading = heading
        self.current_heading = None
        self.tolerance = tolerance
        self.velocity = velocity

    def setup(self, **kwargs: Any) -> None:
        self.logger.debug(f"  {self.name} [Foo::setup()]")

    def initialise(self) -> None:
        self.logger.debug(f"  {self.name} [Foo::initialise()]")

    def update(self) -> py_trees.common.Status:
        self.logger.debug(f"  {self.name} [Foo::update()]")
        if self.heading is None:
            return py_trees.common.Status.FAILURE
        # See if we're at the target heading (shortest signed angular difference in [-180, 180))
        _, _, _, _, orientation = self.worldstate.get_snapshot()
        root = find_root(self)
        signed_error = (self.heading - orientation.heading + 180.0) % 360.0 - 180.0
        error_x = abs(signed_error)
        if error_x < self.tolerance:
            self.feedback_message = f"Arrived at {self.heading}."
            root.command_velocity = (0.0, 0.0)
            return py_trees.common.Status.SUCCESS
        
        if signed_error >= 0.0:
            angular_velocity = self.velocity
        elif signed_error < 0.0:
            angular_velocity = -self.velocity
        
        if error_x < 45:
            # Slow down as we get near.
            angular_velocity *= error_x / 45
        
        self.feedback_message = f"Turning to {self.heading}."
        root.command_velocity = (0.0, angular_velocity)
        return py_trees.common.Status.RUNNING
    
    def terminate(self, new_status: py_trees.common.Status) -> None:
        self.logger.debug(f"  {self.name} [Foo::terminate().terminate()][{self.status}->{new_status}]")
        find_root(self).command_velocity = (0.0, 0.0)

class Stop(py_trees.behaviour.Behaviour):
    def __init__(self, name: str) -> None:
        super().__init__(name)

    def setup(self, **kwargs: Any) -> None:
        self.logger.debug(f"  {self.name} [Foo::setup()]")

    def initialise(self) -> None:
        self.logger.debug(f"  {self.name} [Foo::initialise()]")

    def update(self) -> py_trees.common.Status:
        self.logger.debug(f"  {self.name} [Foo::update()]")
        root = find_root(self)
        root.command_velocity = (0.0, 0.0)
        return py_trees.common.Status.RUNNING
    
    def terminate(self, new_status: py_trees.common.Status) -> None:
        self.logger.debug(f"  {self.name} [Foo::terminate().terminate()][{self.status}->{new_status}]")
