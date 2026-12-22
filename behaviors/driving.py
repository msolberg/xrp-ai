import py_trees
from typing import Any

def find_root(node: py_trees.behaviour.Behaviour) -> py_trees.behaviour.Behaviour:
    current = node
    while current.parent is not None:
        current = current.parent
    return current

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
