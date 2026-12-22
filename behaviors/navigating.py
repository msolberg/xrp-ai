import py_trees
from typing import Any

class CheckHeading(py_trees.behaviour.Behaviour):
    def __init__(self, name: str, worldstate, heading=None, tolerance=None) -> None:
        super().__init__(name)
        self.worldstate = worldstate
        self.current_heading = None
        self.target_heading = heading
        self.tolerance = tolerance

    def setup(self, **kwargs: Any) -> None:
        self.logger.debug(f"  {self.name} [Foo::setup()]")

    def initialise(self) -> None:
        self.logger.debug(f"  {self.name} [Foo::initialise()]")
        if self.heading is None:
            return py_trees.common.Status.FAILURE
        return py_trees.common.Status.SUCCESS

    def update(self) -> py_trees.common.Status:
         self.logger.debug(f"  {self.name} [Foo::update()]")
         # See if we're at the target heading (shortest signed angular difference in [-180, 180))
         signed_error = (self.heading - orientation.heading + 180.0) % 360.0 - 180.0
         error_x = abs(signed_error)
         if error_x > nav.target_heading_tol:
             return py_trees.common.Status.RUNNING
         return py_trees.common.Status.SUCCESS
    
    def terminate(self, new_status: py_trees.common.Status) -> None:
        self.logger.debug(f"  {self.name} [Foo::terminate().terminate()][{self.status}->{new_status}]")

class SetBehavior(py_trees.behaviour.Behaviour):
    def __init__(self, name: str, worldstate=None, behavior="IDLE") -> None:
        super().__init__(name)
        self.worldstate = worldstate
        self.behavior = behavior

    def setup(self, **kwargs: Any) -> None:
        self.logger.debug(f"  {self.name} [Foo::setup()]")

    def initialise(self) -> None:
        self.logger.debug(f"  {self.name} [Foo::initialise()]")

    def update(self) -> py_trees.common.Status:
        self.logger.debug(f"  {self.name} [Foo::update()]")
        self.worldstate.update_behavior(self.behavior)
        return py_trees.common.Status.SUCCESS
    
    def terminate(self, new_status: py_trees.common.Status) -> None:
        self.logger.debug(f"  {self.name} [Foo::terminate().terminate()][{self.status}->{new_status}]")
