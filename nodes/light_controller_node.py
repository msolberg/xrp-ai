import logging
import math
import threading
import time
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

DEFAULT_LIGHT_MOTOR_ID = 3
VALID_LIGHT_MODES = ("off", "solid", "pulse")
DEFAULT_PULSE_SPEED_HZ = 0.5
DEFAULT_MIN_BRIGHTNESS = 0.1

MIN_SPEED_HZ = 0.1
MAX_SPEED_HZ = 10.0
SOLID_EPSILON = 0.01
ANIMATION_EPSILON = 0.01
ANIMATION_MIN_INTERVAL_S = 0.015


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def _normalize_mode(mode: str) -> str:
    normalized = str(mode).strip().lower()
    if normalized not in VALID_LIGHT_MODES:
        allowed = ", ".join(VALID_LIGHT_MODES)
        raise ValueError(f"Unsupported light mode {mode!r}. Expected one of: {allowed}.")
    return normalized


class LightController:
    """Thread-safe controller for the LEDs wired to Motor 3.

    Worker threads (Executive / LLM tools) update the desired mode and
    brightness safely under a lock, while the 50 Hz main control loop calls
    ``step()`` to retrieve ``(motor_id, effort)`` updates for ``bot``.
    """

    def __init__(
        self,
        motor_id: int = DEFAULT_LIGHT_MOTOR_ID,
        default_min_brightness: float = DEFAULT_MIN_BRIGHTNESS,
    ):
        self._lock = threading.Lock()
        self.motor_id = int(motor_id)
        self.default_min_brightness = _clamp(default_min_brightness, 0.0, 1.0)
        self.mode = "off"
        self.brightness = 0.0
        self.min_brightness = 0.0
        self.speed_hz = 0.0
        self.duration_s: Optional[float] = None
        self.started_at = 0.0
        self.current_effort = 0.0
        self._last_sent_effort: Optional[float] = None
        self._last_sent_at = 0.0
        logger.info("Initializing LightController on Motor %d.", self.motor_id)

    def _evaluate_effort_locked(self, now: float) -> float:
        if self.mode == "off":
            return 0.0

        elapsed = max(0.0, now - self.started_at)
        if self.duration_s is not None and elapsed >= self.duration_s:
            self.mode = "off"
            self.brightness = 0.0
            self.min_brightness = 0.0
            self.speed_hz = 0.0
            self.duration_s = None
            return 0.0

        if self.mode == "solid":
            return self.brightness

        if self.mode == "pulse":
            phase = (elapsed * self.speed_hz) % 1.0
            wave = 0.5 * (1.0 - math.cos(2.0 * math.pi * phase))
            return self.min_brightness + (self.brightness - self.min_brightness) * wave

        return 0.0

    def _serialize_locked(self, now: float) -> Dict[str, Any]:
        remaining: Optional[float] = None
        if self.duration_s is not None and self.mode != "off":
            remaining = round(max(0.0, self.duration_s - max(0.0, now - self.started_at)), 2)
        return {
            "motor_id": self.motor_id,
            "mode": self.mode,
            "brightness": round(self.brightness, 3),
            "min_brightness": round(self.min_brightness, 3),
            "speed_hz": round(self.speed_hz, 3),
            "current_effort": round(self.current_effort, 3),
            "duration_remaining_s": remaining,
        }

    def set_lights(
        self,
        mode: str = "solid",
        brightness: float = 1.0,
        speed_hz: Optional[float] = None,
        min_brightness: Optional[float] = None,
        duration_s: Optional[float] = None,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Configure light mode, brightness, and optional pulse speed/duration."""
        norm_mode = _normalize_mode(mode)
        bright = _clamp(brightness, 0.0, 1.0)

        if duration_s is not None:
            duration_s = float(duration_s)
            if duration_s <= 0.0:
                raise ValueError("duration_s must be greater than 0.")

        if norm_mode == "off" or (norm_mode == "solid" and bright == 0.0):
            norm_mode = "off"
            bright = 0.0
            min_bright = 0.0
            freq = 0.0
        elif norm_mode == "solid":
            min_bright = 0.0
            freq = 0.0
        else:
            raw_min = self.default_min_brightness if min_brightness is None else min_brightness
            min_bright = _clamp(raw_min, 0.0, bright)
            raw_freq = DEFAULT_PULSE_SPEED_HZ if speed_hz is None else float(speed_hz)
            freq = _clamp(raw_freq, MIN_SPEED_HZ, MAX_SPEED_HZ)

        ts = time.monotonic() if now is None else float(now)

        with self._lock:
            self.mode = norm_mode
            self.brightness = round(bright, 3)
            self.min_brightness = round(min_bright, 3)
            self.speed_hz = round(freq, 3)
            self.duration_s = duration_s
            self.started_at = ts
            self.current_effort = round(self._evaluate_effort_locked(ts), 3)
            state = self._serialize_locked(ts)

        return {"status": "ok", **state}

    def turn_on(
        self,
        brightness: float = 1.0,
        duration_s: Optional[float] = None,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Turn the lights on at a steady brightness in [0.0, 1.0]."""
        return self.set_lights(
            mode="solid",
            brightness=brightness,
            duration_s=duration_s,
            now=now,
        )

    def turn_off(self, now: Optional[float] = None) -> Dict[str, Any]:
        """Turn the lights off."""
        return self.set_lights(mode="off", brightness=0.0, now=now)

    def pulse(
        self,
        speed_hz: float = DEFAULT_PULSE_SPEED_HZ,
        brightness: float = 1.0,
        min_brightness: Optional[float] = None,
        duration_s: Optional[float] = None,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Smoothly pulse the lights at ``speed_hz``."""
        return self.set_lights(
            mode="pulse",
            brightness=brightness,
            min_brightness=min_brightness,
            speed_hz=speed_hz,
            duration_s=duration_s,
            now=now,
        )

    def get_snapshot(self, now: Optional[float] = None) -> Dict[str, Any]:
        """Return a thread-safe snapshot of the current light state."""
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            self.current_effort = round(self._evaluate_effort_locked(ts), 3)
            return self._serialize_locked(ts)

    def compute_efforts(
        self, now: Optional[float] = None
    ) -> Tuple[Tuple[int, float], ...]:
        """Return current ``((motor_id, effort),)`` without updating deduplication state."""
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            desired = round(_clamp(self._evaluate_effort_locked(ts), 0.0, 1.0), 3)
            self.current_effort = desired
            return ((self.motor_id, desired),)

    def step(self, now: Optional[float] = None) -> Tuple[Tuple[int, float], ...]:
        """Evaluate light state and return ``((motor_id, effort),)`` when changed."""
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            desired = round(_clamp(self._evaluate_effort_locked(ts), 0.0, 1.0), 3)
            self.current_effort = desired

            last = self._last_sent_effort
            if last is None:
                should_send = True
            elif (desired == 0.0) != (last == 0.0):
                should_send = True
            else:
                delta = round(abs(desired - last), 6)
                if self.mode in ("off", "solid"):
                    should_send = delta >= SOLID_EPSILON
                else:
                    should_send = (
                        delta >= ANIMATION_EPSILON
                        and (ts - self._last_sent_at) >= ANIMATION_MIN_INTERVAL_S
                    )

            if not should_send:
                return ()

            self._last_sent_effort = desired
            self._last_sent_at = ts
            return ((self.motor_id, desired),)

    def turn_off_all(
        self, now: Optional[float] = None
    ) -> Tuple[Tuple[int, float], ...]:
        """Force the lights off and return ``((motor_id, 0.0),)``."""
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            self.mode = "off"
            self.brightness = 0.0
            self.min_brightness = 0.0
            self.speed_hz = 0.0
            self.duration_s = None
            self.current_effort = 0.0
            self.started_at = ts
            self._last_sent_effort = 0.0
            self._last_sent_at = ts
            return ((self.motor_id, 0.0),)
