import math
import time
import threading
import logging
from dataclasses import dataclass, field, replace
from typing import Dict, Optional, Tuple, List, Sequence

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ObjectSignature:
    """Compact feature signature used to match detections across frames."""

    class_id: int
    center: Tuple[float, float]
    size: Tuple[float, float]
    appearance: Tuple[float, ...] = ()


@dataclass(frozen=True)
class DetectedObject:
    """Tracked YOLO object detection in the camera frame."""

    label: str
    class_id: int
    confidence: float
    bbox: Tuple[int, int, int, int]
    error_x: float
    object_id: str = ""
    first_seen: float = 0.0
    last_seen: float = 0.0
    visible: bool = True
    seen_count: int = 1
    confirmed: bool = True
    signature: Optional[ObjectSignature] = None


@dataclass(frozen=True)
class TrackingUpdate:
    """Result of reconciling frame detections with persistent tracked objects."""

    objects: List[DetectedObject]
    appeared: List[DetectedObject]
    disappeared: List[DetectedObject]


def _bbox_iou(b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int]) -> float:
    """Compute Intersection over Union for two (x1, y1, x2, y2) bounding boxes."""
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    area1 = max(0, b1[2] - b1[0]) * max(0, b1[3] - b1[1])
    area2 = max(0, b2[2] - b2[0]) * max(0, b2[3] - b2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def _size_similarity(s1: Tuple[float, float], s2: Tuple[float, float]) -> float:
    """Return normalized bounding-box size similarity in [0.0, 1.0]."""
    w1, h1 = s1
    w2, h2 = s2
    if w1 <= 0.0 or h1 <= 0.0 or w2 <= 0.0 or h2 <= 0.0:
        return 0.0
    rw = min(w1, w2) / max(w1, w2)
    rh = min(h1, h2) / max(h1, h2)
    return math.sqrt(rw * rh)


def _appearance_similarity(
    a1: Tuple[float, ...],
    a2: Tuple[float, ...],
) -> Optional[float]:
    """Return color-grid similarity in [0.0, 1.0], or None if unavailable."""
    if not a1 or not a2 or len(a1) != len(a2):
        return None
    mean_diff = sum(abs(x - y) for x, y in zip(a1, a2)) / len(a1)
    return max(0.0, 1.0 - mean_diff * 2.0)


class ObjectTracker:
    """Maintains persistent object identities and last-seen timestamps across frames."""

    def __init__(
        self,
        object_ttl_s: float = 4.0,
        tentative_ttl_s: float = 1.0,
        min_hits: int = 5,
        max_center_dist: float = 0.4,
        min_similarity: float = 0.4,
    ):
        self.object_ttl_s = float(object_ttl_s)
        self.tentative_ttl_s = float(tentative_ttl_s)
        self.min_hits = max(1, int(min_hits))
        self.max_center_dist = float(max_center_dist)
        self.min_similarity = float(min_similarity)
        self._tracked: List[DetectedObject] = []
        self._label_counts: Dict[str, int] = {}

    def _allocate_id(self, label: str) -> str:
        count = self._label_counts.get(label, 0) + 1
        self._label_counts[label] = count
        return f"{label}-{count}"

    def _signature_similarity(
        self,
        prev_obj: DetectedObject,
        curr_obj: DetectedObject,
    ) -> float:
        """Score how well a new detection matches an existing tracked object."""
        if prev_obj.class_id != curr_obj.class_id or prev_obj.label != curr_obj.label:
            return 0.0
        if prev_obj.signature is None or curr_obj.signature is None:
            return 0.0

        iou = _bbox_iou(prev_obj.bbox, curr_obj.bbox)
        dist = math.hypot(
            curr_obj.signature.center[0] - prev_obj.signature.center[0],
            curr_obj.signature.center[1] - prev_obj.signature.center[1],
        )
        if iou <= 0.0 and dist > self.max_center_dist:
            return 0.0

        pos_score = max(0.0, 1.0 - dist / self.max_center_dist)
        size_score = _size_similarity(prev_obj.signature.size, curr_obj.signature.size)
        app_score = _appearance_similarity(
            prev_obj.signature.appearance,
            curr_obj.signature.appearance,
        )
        if app_score is not None:
            return 0.25 * iou + 0.40 * pos_score + 0.15 * size_score + 0.20 * app_score
        return 0.30 * iou + 0.50 * pos_score + 0.20 * size_score

    def update(
        self,
        detections: Sequence[DetectedObject],
        now: Optional[float] = None,
    ) -> TrackingUpdate:
        """Match current detections against tracked objects and expire stale entries."""
        ts = time.time() if now is None else float(now)

        candidates = []
        for prev_idx, prev_obj in enumerate(self._tracked):
            for curr_idx, curr_obj in enumerate(detections):
                score = self._signature_similarity(prev_obj, curr_obj)
                if score >= self.min_similarity:
                    candidates.append(
                        (score, 1 if prev_obj.visible else 0, prev_obj.last_seen, prev_idx, curr_idx)
                    )

        candidates.sort(reverse=True)
        matched_prev: Dict[int, int] = {}
        matched_curr = set()
        for _, _, _, prev_idx, curr_idx in candidates:
            if prev_idx in matched_prev or curr_idx in matched_curr:
                continue
            matched_prev[prev_idx] = curr_idx
            matched_curr.add(curr_idx)

        next_tracked: List[DetectedObject] = []
        appeared: List[DetectedObject] = []
        disappeared: List[DetectedObject] = []

        for prev_idx, prev_obj in enumerate(self._tracked):
            if prev_idx in matched_prev:
                curr_obj = detections[matched_prev[prev_idx]]
                seen_count = prev_obj.seen_count + 1
                is_confirmed = prev_obj.confirmed or seen_count >= self.min_hits
                just_confirmed = is_confirmed and not prev_obj.confirmed
                object_id = (
                    prev_obj.object_id
                    if prev_obj.object_id or not is_confirmed
                    else self._allocate_id(curr_obj.label)
                )
                updated_obj = replace(
                    curr_obj,
                    object_id=object_id,
                    first_seen=prev_obj.first_seen,
                    last_seen=ts,
                    visible=True,
                    seen_count=seen_count,
                    confirmed=is_confirmed,
                )
                next_tracked.append(updated_obj)
                if just_confirmed:
                    appeared.append(updated_obj)
            else:
                ttl = self.object_ttl_s if prev_obj.confirmed else self.tentative_ttl_s
                if (ts - prev_obj.last_seen) < ttl:
                    next_tracked.append(replace(prev_obj, visible=False))
                elif prev_obj.confirmed:
                    disappeared.append(replace(prev_obj, visible=False))

        for curr_idx, curr_obj in enumerate(detections):
            if curr_idx in matched_curr:
                continue
            is_confirmed = self.min_hits <= 1
            object_id = (
                curr_obj.object_id
                if curr_obj.object_id or not is_confirmed
                else self._allocate_id(curr_obj.label)
            )
            new_obj = replace(
                curr_obj,
                object_id=object_id,
                first_seen=ts,
                last_seen=ts,
                visible=True,
                seen_count=1,
                confirmed=is_confirmed,
            )
            next_tracked.append(new_obj)
            if is_confirmed:
                appeared.append(new_obj)

        self._tracked = next_tracked
        confirmed_objects = [obj for obj in next_tracked if obj.confirmed]
        return TrackingUpdate(
            objects=confirmed_objects,
            appeared=appeared,
            disappeared=disappeared,
        )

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
        now: Optional[float] = None,
    ):
        with self._lock:
            ts = time.time() if now is None else float(now)
            self.perception.target_label = label
            self.perception.target_bbox = bbox
            self.perception.target_error_x = error_x
            # If the target has left the frame, error_x will be set to 0.
            # This will save the last error_x so the robot can guess where to look
            if error_x != 0:
                self.perception.target_last_error_x = error_x
            self.perception.target_timestamp = ts
            if objects is not None:
                self.perception.objects = list(objects)
                self.perception.objects_timestamp = ts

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
