import time
import threading
import logging
from dataclasses import dataclass, field, replace
from typing import Optional, Tuple, List, Sequence

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class DetectedObject:
    """Single YOLO object detection in the camera frame."""

    label: str
    class_id: int
    confidence: float
    bbox: Tuple[int, int, int, int]
    error_x: float

@dataclass
class PerceptionState:
    target_label: Optional[str] = None
    target_bbox: Optional[Tuple[int, int, int, int]] = None
    target_error_x: float = 0.0          # Normalized [-1.0, 1.0]
    target_last_error_x: float = 0.0     # This is the last time we saw it.
    target_timestamp: float = 0.0
    objects: List[DetectedObject] = field(default_factory=list)
    objects_timestamp: float = 0.0
    obstacle_distance_cm: float = 2.0     # Ultrasonic rangefinder (HC-SR04)
    rangefinder_timestamp: float = 0.0

@dataclass
class OdometryState:
    linear_velocity: float = 0.0
    left_distance_cm: float = 0.0
    right_distance_cm: float = 0.0
    total_distance_cm: float = 0.0
    last_update: float = 0.0

@dataclass
class OrientationState:
    heading: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0

@dataclass
class DiagnosticsState:
    battery_volts: float = 8.4
    pico_temp_c: float = 40.0
    comm_drop_count: int = 0
    last_pico_ping: float = 0.0
    jetson_power_watts: float = 4.0
    jetson_mem_total: int = 7315216
    jetson_mem_available: int = 6449656
    jetson_gpu_load_pct: float = 0.0
    jetson_load_avg_1m: float = 0.0

@dataclass
class EnvironmentState:
    air_temperature_c: float = 24.00
    air_humidity_pct: float = 48.00
    air_pressure_hpa: float = 986.00

class WorldState:
    def __init__(self):
        logger.info("Initializing World State.")
        self._lock = threading.Lock()
        self.perception = PerceptionState()
        self.odometry = OdometryState()
        self.orientation = OrientationState()
        self.diagnostics = DiagnosticsState()
        self.environment = EnvironmentState()
        self.behavior: str = "IDLE"

    # --- Worker Ingestion Methods (Thread-Safe) ---

    def update_behavior(self, behavior):
        with self._lock:
            logger.info(f"Setting behavior to {behavior}")
            self.behavior = behavior
    
    def update_vision(
        self,
        label: Optional[str],
        bbox: Optional[Tuple[int, int, int, int]],
        error_x: float,
        objects: Optional[Sequence[DetectedObject]] = None,
    ):
        with self._lock:
            now = time.time()
            self.perception.target_label = label
            self.perception.target_bbox = bbox
            self.perception.target_error_x = error_x
            # If the target has left the frame, error_x will be set to 0.
            # This will save the last error_x so the robot can guess where to look
            if error_x != 0:
                self.perception.target_last_error_x = error_x
            self.perception.target_timestamp = now
            if objects is not None:
                self.perception.objects = list(objects)
                self.perception.objects_timestamp = now

    def update_rangefinder(self, distance_cm: float):
        with self._lock:
            # TODO - this might not be the distance to the target
            self.perception.obstacle_distance_cm = distance_cm
            self.perception.rangefinder_timestamp = time.time()

    def update_orientation(self, heading: float, yaw: float, pitch: float, roll: float):
        with self._lock:
            self.orientation.heading = heading
            self.orientation.yaw = yaw
            self.orientation.pitch = pitch
            self.orientation.roll = roll

    def update_odometry(self, left_distance_cm: float, right_distance_cm: float, heading: float):
        with self._lock:
            # There's probably a way to figure these out using the three variables
            # but for now, just record them.
            now = time.time()
            last_distance = self.odometry.total_distance_cm
            self.odometry.left_distance_cm = left_distance_cm
            self.odometry.right_distance_cm = right_distance_cm
            # Terrible approximation below
            self.odometry.total_distance_cm = (left_distance_cm + right_distance_cm) / 2
            # Even more terrible approximations
            self.odometry.linear_velocity = (self.odometry.total_distance_cm - last_distance) / (now - self.odometry.last_update)
            self.odometry.last_update = now
            # TODO: Figure out where we are based on the data here.

    def update_diagnostics(self, volts: float, temp_c: float):
        with self._lock:
            self.diagnostics.battery_volts = volts
            self.diagnostics.pico_temp_c = temp_c
            self.diagnostics.last_pico_ping = time.time()

    def update_jetson_diagnostics(self, watts: float, mem_total: int, mem_available: int, gpu_load_pct: float, load_avg_1m: float):
        with self._lock:
            self.jetson_power_watts = watts
            self.jetson_mem_total = mem_total
            self.jetson_mem_available = mem_available
            self.jetson_gpu_load_pct = gpu_load_pct
            self.jetson_load_avg_1m = load_avg_1m

    def get_environment(self):
        """Return a shallow copy of the environment data"""
        with self._lock:
            return EnvironmentState(**self.environment.__dict__)
    
    def update_environment(self, temperature: float, humidity: float, pressure: float):
        logger.debug(f"Updating Environment with {temperature}, {humidity}, and {pressure}.")
        with self._lock:
            self.environment.air_temperature_c = temperature
            self.environment.air_humidity_pct = humidity
            self.environment.air_pressure_hpa = pressure
    
    # --- Fast Consumer Snapshot ---

    def get_snapshot(self):
        """Returns shallow copies of telemetry groupings."""
        with self._lock:
            return (
                self.behavior,
                replace(self.perception, objects=list(self.perception.objects)),
                OdometryState(**self.odometry.__dict__),
                DiagnosticsState(**self.diagnostics.__dict__),
                OrientationState(**self.orientation.__dict__)
            )
