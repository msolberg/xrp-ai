import time
from typing import Any, Dict

from tools.base import Tool, ToolContext

MAX_LINEAR_VELOCITY_CM_S = 50.0
MAX_ANGULAR_VELOCITY_DEG_S = 180.0
DEFAULT_TURN_SPEED_DEG_S = 90.0
STOP_DISTANCE_CM = 40.0
ALLOWED_AUTONOMOUS_BEHAVIORS = ("IDLE", "TRACKING", "FOLLOWING")


def _require_context(ctx: ToolContext) -> None:
    """Ensure WorldState and Navigator are present on the tool context."""
    if ctx is None or ctx.worldstate is None or ctx.nav is None:
        raise RuntimeError("Motor tools require both worldstate and nav in ToolContext.")


def _clamp(value: float, limit: float) -> float:
    """Clamp a numeric setpoint symmetrically to [-limit, limit]."""
    return max(-limit, min(limit, float(value)))


def _shortest_angle_diff(target_deg: float, current_deg: float) -> float:
    """Return the signed shortest angular difference in [-180.0, 180.0)."""
    return ((float(target_deg) - float(current_deg) + 180.0) % 360.0) - 180.0


def _start_turn(
    ctx: ToolContext,
    target_heading: float,
    signed_delta: float,
    speed_deg_s: float,
) -> Dict[str, Any]:
    """Configure Navigator and WorldState for an in-place turn to target_heading."""
    speed = min(MAX_ANGULAR_VELOCITY_DEG_S, abs(float(speed_deg_s)))
    if speed == 0.0:
        speed = DEFAULT_TURN_SPEED_DEG_S

    tol = float(ctx.nav.target_heading_tol)
    ctx.nav.set_target_heading(target_heading)
    ctx.nav.set_target_linear_velocity(0.0)

    if abs(signed_delta) < tol:
        ctx.nav.set_target_angular_velocity(0.0)
        ctx.worldstate.update_behavior("IDLE")
        return {
            "status": "already_at_target",
            "behavior": "IDLE",
            "target_heading_deg": round(ctx.nav.target_heading, 2),
            "delta_deg": round(signed_delta, 2),
        }

    angular_velocity = speed if signed_delta >= 0.0 else -speed
    ctx.nav.set_target_angular_velocity(angular_velocity)
    ctx.worldstate.update_behavior("TURNING")
    return {
        "status": "turning",
        "behavior": "TURNING",
        "target_heading_deg": round(ctx.nav.target_heading, 2),
        "delta_deg": round(signed_delta, 2),
        "angular_velocity_deg_s": round(angular_velocity, 2),
    }


def drive(
    ctx: ToolContext,
    linear_velocity: float,
    angular_velocity: float = 0.0,
) -> Dict[str, Any]:
    """Drive the robot at a target linear (cm/s) and optional angular (deg/s) velocity."""
    _require_context(ctx)
    lin = _clamp(linear_velocity, MAX_LINEAR_VELOCITY_CM_S)
    ang = _clamp(angular_velocity, MAX_ANGULAR_VELOCITY_DEG_S)

    if lin == 0.0 and ang == 0.0:
        return stop(ctx)

    _, perception, _, _, orientation = ctx.worldstate.get_snapshot()
    ctx.nav.set_target_heading(orientation.heading)
    ctx.nav.set_target_linear_velocity(lin)
    ctx.nav.set_target_angular_velocity(ang)
    ctx.worldstate.update_behavior("DRIVING")

    result: Dict[str, Any] = {
        "status": "driving",
        "behavior": "DRIVING",
        "linear_velocity_cm_s": round(lin, 2),
        "angular_velocity_deg_s": round(ang, 2),
        "target_heading_deg": round(ctx.nav.target_heading, 2),
    }
    if (
        lin > 0.0
        and perception.rangefinder_timestamp > 0.0
        and perception.obstacle_distance_cm is not None
        and 0.0 < perception.obstacle_distance_cm <= STOP_DISTANCE_CM
    ):
        result["obstacle_warning"] = (
            f"Obstacle detected at {round(perception.obstacle_distance_cm, 1)} cm; "
            f"forward motion is blocked within {int(STOP_DISTANCE_CM)} cm."
        )
    return result


def turn(
    ctx: ToolContext,
    angle_deg: float,
    speed_deg_s: float = DEFAULT_TURN_SPEED_DEG_S,
) -> Dict[str, Any]:
    """Turn the robot in place by a relative angle in degrees (+ left, - right)."""
    _require_context(ctx)
    _, _, _, _, orientation = ctx.worldstate.get_snapshot()

    delta = float(angle_deg)
    if delta < -180.0 or delta > 180.0:
        delta = _shortest_angle_diff(delta, 0.0)

    target_heading = (orientation.heading + delta) % 360.0
    return _start_turn(ctx, target_heading, delta, speed_deg_s)


def set_heading(
    ctx: ToolContext,
    heading_deg: float,
    speed_deg_s: float = DEFAULT_TURN_SPEED_DEG_S,
) -> Dict[str, Any]:
    """Turn the robot in place to an absolute IMU heading in [0, 360) degrees."""
    _require_context(ctx)
    _, _, _, _, orientation = ctx.worldstate.get_snapshot()
    target_heading = float(heading_deg) % 360.0
    signed_delta = _shortest_angle_diff(target_heading, orientation.heading)
    return _start_turn(ctx, target_heading, signed_delta, speed_deg_s)


def stop(ctx: ToolContext) -> Dict[str, Any]:
    """Stop all robot motion and switch behavior to IDLE."""
    _require_context(ctx)
    ctx.nav.set_target_linear_velocity(0.0)
    ctx.nav.set_target_angular_velocity(0.0)
    ctx.worldstate.update_behavior("IDLE")
    return {
        "status": "stopped",
        "behavior": "IDLE",
    }


def set_behavior(ctx: ToolContext, behavior: str) -> Dict[str, Any]:
    """Switch between IDLE, TRACKING, and FOLLOWING behaviors."""
    _require_context(ctx)
    normalized = str(behavior).strip().upper()
    if normalized not in ALLOWED_AUTONOMOUS_BEHAVIORS:
        allowed = ", ".join(ALLOWED_AUTONOMOUS_BEHAVIORS)
        raise ValueError(f"Unsupported behavior {behavior!r}. Expected one of: {allowed}.")

    ctx.nav.set_target_linear_velocity(0.0)
    ctx.nav.set_target_angular_velocity(0.0)
    ctx.worldstate.update_behavior(normalized)
    return {
        "status": "ok",
        "behavior": normalized,
    }


def get_robot_state(ctx: ToolContext) -> Dict[str, Any]:
    """Return current WorldState telemetry and Navigator motion targets."""
    _require_context(ctx)
    behavior, perception, odometry, diagnostics, orientation = ctx.worldstate.get_snapshot()
    nav_state = ctx.nav.get_snapshot()

    now = time.time()
    return {
        "behavior": behavior,
        "orientation": {
            "heading_deg": round(orientation.heading, 2),
            "yaw_deg": round(orientation.yaw, 2),
            "pitch_deg": round(orientation.pitch, 2),
            "roll_deg": round(orientation.roll, 2),
        },
        "perception": {
            "obstacle_distance_cm": (
                round(perception.obstacle_distance_cm, 2)
                if perception.obstacle_distance_cm is not None
                else None
            ),
            "target_label": perception.target_label,
            "target_error_x": round(perception.target_error_x, 3),
            "objects": [
                {
                    "object_id": obj.object_id,
                    "label": obj.label,
                    "confidence": round(obj.confidence, 3),
                    "bbox": list(obj.bbox),
                    "error_x": round(obj.error_x, 3),
                    "visible": obj.visible,
                    "first_seen": round(obj.first_seen, 3),
                    "last_seen": round(obj.last_seen, 3),
                    "last_seen_ago_s": round(max(0.0, now - obj.last_seen), 2)
                    if obj.last_seen > 0.0
                    else None,
                }
                for obj in perception.objects
            ],
        },
        "odometry": {
            "linear_velocity_cm_s": round(odometry.linear_velocity, 2),
            "total_distance_cm": round(odometry.total_distance_cm, 2),
            "left_distance_cm": round(odometry.left_distance_cm, 2),
            "right_distance_cm": round(odometry.right_distance_cm, 2),
        },
        "diagnostics": {
            "battery_volts": round(diagnostics.battery_volts, 2),
            "pico_temp_c": round(diagnostics.pico_temp_c, 1),
            "jetson_power_watts": round(diagnostics.jetson_power_watts, 2),
            "jetson_mem_total": round(diagnostics.jetson_mem_total, 1),
            "jetson_mem_available": round(diagnostics.jetson_mem_available, 1),
            "jetson_gpu_load_pct": round(diagnostics.jetson_gpu_load_pct, 2),
            "jetson_load_avg_1m": round(diagnostics.jetson_load_avg_1m, 2)
        },
        "navigation": {
            "target_heading_deg": round(float(nav_state["target_heading"]), 2),
            "target_linear_velocity_cm_s": round(float(nav_state["target_linear_velocity"]), 2),
            "target_angular_velocity_deg_s": round(float(nav_state["target_angular_velocity"]), 2),
        },
    }


DRIVE_TOOL = Tool(
    name="drive",
    handler=drive,
    needs_context=True,
    schema={
        "name": "drive",
        "description": (
            "Drive the robot continuously at a target linear velocity (cm/s) and optional "
            "angular velocity (deg/s). Positive linear_velocity moves forward, negative moves "
            "backward (typical cruising speed is 30 cm/s, max 50 cm/s). Positive angular_velocity "
            "curves left (counter-clockwise), negative curves right (clockwise)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "linear_velocity": {
                    "type": "number",
                    "description": "Forward/backward speed in cm/s ([-50, 50]; positive is forward, negative is backward).",
                },
                "angular_velocity": {
                    "type": "number",
                    "description": "Optional rotational turn rate in deg/s while driving ([-180, 180]; positive turns left, negative turns right, default 0).",
                },
            },
            "required": ["linear_velocity"],
        },
    },
)

TURN_TOOL = Tool(
    name="turn",
    handler=turn,
    needs_context=True,
    schema={
        "name": "turn",
        "description": (
            "Turn the robot in place by a relative angle in degrees from its current heading. "
            "Positive angles turn left (counter-clockwise), negative angles turn right (clockwise). "
            "For example, 90 turns left 90 degrees, -90 turns right 90 degrees, and 180 turns around."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "angle_deg": {
                    "type": "number",
                    "description": "Relative angle to turn in degrees ([-180, 180]; positive is left/CCW, negative is right/CW).",
                },
                "speed_deg_s": {
                    "type": "number",
                    "description": "Optional turn speed magnitude in deg/s (default 90, max 180).",
                },
            },
            "required": ["angle_deg"],
        },
    },
)

SET_HEADING_TOOL = Tool(
    name="set_heading",
    handler=set_heading,
    needs_context=True,
    schema={
        "name": "set_heading",
        "description": (
            "Turn the robot in place to face an absolute IMU heading in degrees [0, 360), "
            "automatically choosing the shortest turn direction."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "heading_deg": {
                    "type": "number",
                    "description": "Target absolute heading in degrees [0, 360).",
                },
                "speed_deg_s": {
                    "type": "number",
                    "description": "Optional turn speed magnitude in deg/s (default 90, max 180).",
                },
            },
            "required": ["heading_deg"],
        },
    },
)

STOP_TOOL = Tool(
    name="stop",
    handler=stop,
    needs_context=True,
    schema={
        "name": "stop",
        "description": "Immediately stop all robot movement and return to IDLE behavior.",
        "parameters": {
            "type": "object",
            "properties": {},
        },
    },
)

SET_BEHAVIOR_TOOL = Tool(
    name="set_behavior",
    handler=set_behavior,
    needs_context=True,
    schema={
        "name": "set_behavior",
        "description": (
            "Set the robot's autonomous behavior mode: IDLE (stopped), TRACKING (pivot in place "
            "to keep a detected person centered), or FOLLOWING (drive and steer to follow a person)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "behavior": {
                    "type": "string",
                    "enum": ["IDLE", "TRACKING", "FOLLOWING"],
                    "description": "The target behavior mode.",
                },
            },
            "required": ["behavior"],
        },
    },
)

GET_ROBOT_STATE_TOOL = Tool(
    name="get_robot_state",
    handler=get_robot_state,
    needs_context=True,
    schema={
        "name": "get_robot_state",
        "description": (
            "Read the robot's current state, including behavior, IMU orientation/heading, "
            "rangefinder obstacle distance, camera person detection and detected objects, "
            "wheel odometry, diagnostics, and current navigation targets."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
        },
    },
)

MOTOR_TOOLS = [
    DRIVE_TOOL,
    TURN_TOOL,
    SET_HEADING_TOOL,
    STOP_TOOL,
    SET_BEHAVIOR_TOOL,
    GET_ROBOT_STATE_TOOL,
]
