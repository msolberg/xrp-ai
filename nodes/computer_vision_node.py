import time
import queue
import threading
import logging
import math
import json
import os
from typing import List, Optional, Tuple
import torch
from ultralytics import YOLO
from ultralytics.utils import LOGGER
import cv2

from state.eventloop import RotobotEvent
from state.worldstate import DetectedObject, ObjectSignature, ObjectTracker, WorldState

logger = logging.getLogger(__name__)

LOGGER.setLevel(logging.ERROR)

TARGET_FPS = 30.0


class CameraWatcher(threading.Thread):
    def __init__(self, event_queue: queue.Queue, device, worldstate):
        super().__init__(daemon=True)
        logger.info("Initializing Camera Watcher.")
        self.event_queue = event_queue
        self.device = device
        self.cap = cv2.VideoCapture(self.device)
        if not self.cap.isOpened():
            logger.error(f"Error: Could not open camera at index {self.device}")
        else:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)

        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = TARGET_FPS
        actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
        logger.info(
            f"Recording from camera {self.device} ({self.width}x{self.height}, camera {actual_fps:.1f} FPS, output {self.fps:.1f} FPS)..."
        )
        
        self.rec_dir = "DCIM"
        self.annotate_video = True
        self.output = None
        
        self.model = YOLO("yolo26n.pt")
        self.use_half = bool(torch.cuda.is_available())
        logger.info(f"YOLO inference using CUDA FP16: {self.use_half}")
        self.worldstate = worldstate
        self.tracker = ObjectTracker(object_ttl_s=4.0, tentative_ttl_s=1.0, min_hits=5)
        
        self._stop_event = threading.Event()
        self._last_write_time = None
        self._frame_debt = 0.0
        self.running = True

    def _get_output_filename(self):
        # Returns the name of the next video file to write
        nums = []
        try:
            files = os.listdir(self.rec_dir)
            for f in files:
                if f[-3:] == 'MP4':
                    nums.append(int(f[4:8]))
        except Exception as e:
            logger.info(f"Couldn't read video output directory {self.rec_dir}: {e}")
        if len(nums):
            nums.sort()
            n = nums[-1] + 1
            filename = self.rec_dir + "/" + "RTBT" + f"{n:04d}" + ".MP4"
        else:
            filename = self.rec_dir + "/" + "RTBT0001.MP4"
        return filename

    def annotate_frame(self, frame, person_info):
        overlay = frame.copy()
        behavior, perception, odometry, diagnostics, orientation = self.worldstate.get_snapshot()

        line1 = f"{behavior}"
        if perception.target_label:
            line1 = line1 + f" T:{perception.target_error_x:.2f}"
        line2 = f"V:{odometry.linear_velocity:.2f} H:{orientation.heading:.2f} O:{perception.obstacle_distance_cm:.2f}"
        
        # Text box properties
        box_width = 320
        box_height = 80
        margin = 15
        
        # Box top-left: (x1, y1), bottom-right: (x2, y2)
        x1 = margin
        y1 = self.height - margin - box_height
        x2 = margin + box_width
        y2 = self.height - margin
        
        # Text baselines positioned inside the badge
        line1_pos = (x1 + 10, y1 + 30)
        line2_pos = (x1 + 10, y1 + 65)
        
        # Text appearance settings
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        text_color = (0, 255, 0)       # Green (BGR)
        thickness = 2
        
        # Draw a dark background rectangle in the bottom-left for readability
        cv2.rectangle(overlay, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 0), -1)
        # Draw Line 1
        cv2.putText(
            frame,
            line1,
            line1_pos,
            font,
            font_scale,
            text_color,
            thickness,
            cv2.LINE_AA,
        )
        
        # Draw Line 2 (offset y down to avoid overlap)
        cv2.putText(
            frame,
            line2,
            line2_pos,
            font,
            font_scale,
            text_color,
            thickness,
            cv2.LINE_AA,
        )
        
        # Blend the frame and the overlay
        output = cv2.addWeighted(frame, 0.5, overlay, 0.5, 0)
        return output

    @staticmethod
    def _resolve_class_name(model, cls_id: int) -> str:
        """Resolve a YOLO class ID to its human-readable label."""
        names = getattr(model, "names", None)
        if isinstance(names, dict):
            return str(names.get(cls_id, cls_id))
        if isinstance(names, (list, tuple)) and 0 <= cls_id < len(names):
            return str(names[cls_id])
        return str(cls_id)

    def _iter_detections(self, results, model):
        """Yield (cls_id, cls_name, coords, conf) tuples from YOLO inference results."""
        if not results or len(results) == 0 or results[0].boxes is None:
            return

        boxes = results[0].boxes
        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i].item())
            cls_name = self._resolve_class_name(model, cls_id)
            coords = boxes.xyxy[i].tolist()
            conf = float(boxes.conf[i].item())
            yield cls_id, cls_name, coords, conf

    @staticmethod
    def _extract_appearance_signature(frame, coords) -> Tuple[float, ...]:
        """Extract a compact 2x2 normalized color-grid signature from a frame crop."""
        if (
            frame is None
            or not hasattr(frame, "shape")
            or len(frame.shape) < 2
            or not hasattr(frame, "__getitem__")
        ):
            return ()

        frame_h, frame_w = int(frame.shape[0]), int(frame.shape[1])
        if frame_h <= 0 or frame_w <= 0:
            return ()

        x1 = max(0, min(frame_w - 1, int(math.floor(coords[0]))))
        y1 = max(0, min(frame_h - 1, int(math.floor(coords[1]))))
        x2 = max(0, min(frame_w, int(math.ceil(coords[2]))))
        y2 = max(0, min(frame_h, int(math.ceil(coords[3]))))
        if x2 <= x1 or y2 <= y1:
            return ()

        crop = frame[y1:y2, x1:x2]
        if len(crop.shape) >= 3 and crop.shape[2] >= 3:
            crop = crop[:, :, :3]

        ch, cw = int(crop.shape[0]), int(crop.shape[1])
        if ch >= 2 and cw >= 2:
            my, mx = ch // 2, cw // 2
            quads = (
                crop[:my, :mx],
                crop[:my, mx:],
                crop[my:, :mx],
                crop[my:, mx:],
            )
        else:
            quads = (crop, crop, crop, crop)

        features: List[float] = []
        for quad in quads:
            if len(quad.shape) >= 3:
                means = quad.mean(axis=(0, 1))
                for val in means:
                    features.append(round(float(val) / 255.0, 4))
            else:
                features.append(round(float(quad.mean()) / 255.0, 4))
        return tuple(features)

    def _build_signature(
        self,
        cls_id: int,
        coords,
        frame,
        frame_width: int,
        frame_height: int,
    ) -> ObjectSignature:
        """Build a normalized spatial + optional appearance signature for a detection."""
        x1, y1, x2, y2 = coords
        if frame_width > 0 and frame_height > 0:
            cx = max(0.0, min(1.0, ((x1 + x2) / 2.0) / frame_width))
            cy = max(0.0, min(1.0, ((y1 + y2) / 2.0) / frame_height))
            bw = max(0.0, min(1.0, (x2 - x1) / frame_width))
            bh = max(0.0, min(1.0, (y2 - y1) / frame_height))
        else:
            cx, cy, bw, bh = 0.0, 0.0, 0.0, 0.0

        appearance = self._extract_appearance_signature(frame, coords)
        return ObjectSignature(
            class_id=cls_id,
            center=(round(cx, 4), round(cy, 4)),
            size=(round(bw, 4), round(bh, 4)),
            appearance=appearance,
        )

    def extract_detections(self, results, model, frame_or_width) -> List[DetectedObject]:
        """Extract all YOLO detections as DetectedObject entries with signatures."""
        if isinstance(frame_or_width, int):
            frame = None
            frame_width = frame_or_width
            frame_height = self.height
        else:
            frame = frame_or_width
            frame_width = self._get_frame_width(frame)
            frame_height = self._get_frame_height(frame)

        detections: List[DetectedObject] = []
        for cls_id, cls_name, coords, conf in self._iter_detections(results, model):
            bbox = tuple(int(round(v)) for v in coords)
            error_x = self._compute_error_x(coords, frame_width)
            signature = self._build_signature(cls_id, coords, frame, frame_width, frame_height)
            detections.append(
                DetectedObject(
                    label=cls_name,
                    class_id=cls_id,
                    confidence=conf,
                    bbox=bbox,
                    error_x=error_x,
                    signature=signature,
                )
            )
        return detections

    def find_primary_person(self, results, model):
        """
        Finds person detections and returns the primary target (largest bounding box).
        Returns ((x1, y1, x2, y2), conf) or None if no person found.
        """
        best_target = None
        max_area = 0.0

        for cls_id, cls_name, coords, conf in self._iter_detections(results, model):
            if cls_name == "person" or cls_id == 0:
                x1, y1, x2, y2 = coords
                area = (x2 - x1) * (y2 - y1)

                if area > max_area:
                    max_area = area
                    best_target = ((x1, y1, x2, y2), conf)

        return best_target

    def _get_frame_width(self, frame) -> int:
        """Return frame width in pixels, falling back to configured capture width."""
        if frame is not None and hasattr(frame, "shape") and len(frame.shape) >= 2:
            return int(frame.shape[1])
        return self.width

    def _get_frame_height(self, frame) -> int:
        """Return frame height in pixels, falling back to configured capture height."""
        if frame is not None and hasattr(frame, "shape") and len(frame.shape) >= 2:
            return int(frame.shape[0])
        return self.height

    def _compute_error_x(self, bbox, frame_width: int) -> float:
        """Compute normalized horizontal offset in [-1.0, 1.0] from frame center."""
        if frame_width <= 0:
            return 0.0
        x1, _, x2, _ = bbox
        center_x = (x1 + x2) / 2.0
        half_width = frame_width / 2.0
        error_x = (center_x - half_width) / half_width
        return max(-1.0, min(1.0, error_x))

    @staticmethod
    def _object_event_payload(obj: DetectedObject, now: Optional[float] = None) -> dict:
        """Build a JSON-serializable payload dict for an object lifecycle event."""
        payload = {
            "object_id": obj.object_id,
            "label": obj.label,
            "class_id": obj.class_id,
            "confidence": round(obj.confidence, 3),
            "bbox": list(obj.bbox),
            "error_x": round(obj.error_x, 3),
            "first_seen": obj.first_seen,
            "last_seen": obj.last_seen,
            "seen_count": obj.seen_count,
        }
        if now is not None:
            payload["last_seen_ago_s"] = round(max(0.0, now - obj.last_seen), 3)
        return payload

    def _emit_object_events(self, tracking, now: float) -> None:
        """Publish OBJECT_APPEARED and OBJECT_DISAPPEARED events to event_queue."""
        if self.event_queue is None:
            return
        for obj in tracking.appeared:
            self.event_queue.put(
                RotobotEvent("OBJECT_APPEARED", self._object_event_payload(obj))
            )
        for obj in tracking.disappeared:
            self.event_queue.put(
                RotobotEvent(
                    "OBJECT_DISAPPEARED",
                    self._object_event_payload(obj, now=now),
                )
            )

    def _update_worldstate_vision(
        self,
        person_info,
        frame,
        detections: Optional[List[DetectedObject]] = None,
        now: Optional[float] = None,
    ):
        """Update WorldState with the latest primary person target and tracked objects."""
        if self.worldstate is None:
            return
        if person_info is None:
            self.worldstate.update_vision(None, None, 0.0, objects=detections, now=now)
            return

        coords, _ = person_info
        frame_width = self._get_frame_width(frame)
        error_x = self._compute_error_x(coords, frame_width)
        bbox = tuple(int(round(v)) for v in coords)
        self.worldstate.update_vision("person", bbox, error_x, objects=detections, now=now)
    
    def record(self):
        """Record the video stream to a file"""
        output_filename = self._get_output_filename()
        self.fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.output = cv2.VideoWriter(output_filename, self.fourcc, self.fps, (self.width, self.height))

    def stop_recording(self):
        """Stop recording"""
        if self.output is not None:
            self.output.release()
            self.output = None
    
    def stop(self):
        """Signal the camera watcher thread to stop."""
        self.running = False
        self._stop_event.set()

    def _pace_frame(self, next_frame_time: float, frame_interval: float) -> float:
        """Cap loop rate to target FPS without bursting after slow inference."""
        next_frame_time += frame_interval
        remaining = next_frame_time - time.monotonic()
        if remaining > 0:
            self._stop_event.wait(remaining)
            return next_frame_time
        return time.monotonic()

    def _write_video_frame(self, frame, now: float) -> None:
        """Write frame to VideoWriter, repeating if needed so 30 FPS output stays 1x real-time."""
        if not self.output:
            return
        if self._last_write_time is None:
            self._last_write_time = now
            self._frame_debt = 0.0
            self.output.write(frame)
            return

        elapsed = min(max(0.0, now - self._last_write_time), 1.0)
        self._last_write_time = now
        self._frame_debt += elapsed * self.fps
        repeat_count = max(1, int(round(self._frame_debt)))
        self._frame_debt -= repeat_count
        for _ in range(repeat_count):
            self.output.write(frame)
    
    def run(self):
        try:
            self.record()
            self._last_write_time = None
            self._frame_debt = 0.0
            frame_interval = 1.0 / self.fps
            next_frame_time = time.monotonic()
            while self.running:
                success, frame = self.cap.read()
                if not success:
                    print("Warning: Dropped frame or camera disconnected.")
                    break
                
                # Run inference
                inference_start = time.perf_counter()
                results = self.model(frame, conf=0.5, verbose=False)
                inference_ms = (time.perf_counter() - inference_start) * 1000.0
                labeled_frame = results[0].plot()
                
                # Extract all detections, reconcile identities over time, and find primary person
                now = time.time()
                raw_detections = self.extract_detections(results, self.model, frame)
                tracking = self.tracker.update(raw_detections, now=now)
                for obj in tracking.appeared:
                    logger.debug(
                        f"New object detected: {obj.object_id} ({obj.label}, "
                        f"conf={obj.confidence:.2f}, error_x={obj.error_x:.2f})"
                    )
                for obj in tracking.disappeared:
                    age_s = max(0.0, now - obj.last_seen)
                    logger.debug(
                        f"Object expired: {obj.object_id} ({obj.label}, "
                        f"seen_count={obj.seen_count}, last_seen={age_s:.2f}s ago)"
                    )
                person_info = self.find_primary_person(results, self.model)
                logger.debug(
                    f"Found person at {person_info}; {len(tracking.objects)} tracked "
                    f"(+{len(tracking.appeared)}/-{len(tracking.disappeared)}, "
                    f"inference: {inference_ms:.1f}ms)"
                )
                self._update_worldstate_vision(
                    person_info,
                    frame,
                    detections=tracking.objects,
                    now=now,
                )
                self._emit_object_events(tracking, now)
                
                if self.output:
                    if self.annotate_video:
                        f = self.annotate_frame(labeled_frame, person_info)
                    else:
                        f = frame
                    self._write_video_frame(f, time.monotonic())

                next_frame_time = self._pace_frame(next_frame_time, frame_interval)
        finally:
            if self.cap is not None:
                self.stop_recording()
                self.cap.release()
