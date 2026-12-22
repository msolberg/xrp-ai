from typing import Any, Dict

from tools.base import Tool, ToolContext


def _require_context(ctx: ToolContext) -> None:
    """Ensure LightController is present on the tool context."""
    if ctx is None or ctx.lights is None:
        raise RuntimeError("Light tools require lights in ToolContext.")


def set_lights(
    ctx: ToolContext,
    mode: str = "solid",
    brightness: float = 1.0,
) -> Dict[str, Any]:
    """Control the robot's LED lights."""
    _require_context(ctx)
    state = ctx.lights.set_lights(mode=mode, brightness=brightness)
    return {
        "status": "ok",
        "mode": state["mode"],
        "brightness": state["brightness"],
    }


def get_lights_state(ctx: ToolContext) -> Dict[str, Any]:
    """Return current mode and brightness for the robot's lights."""
    _require_context(ctx)
    state = ctx.lights.get_snapshot()
    return {
        "mode": state["mode"],
        "brightness": state["brightness"],
    }


SET_LIGHTS_TOOL = Tool(
    name="set_lights",
    handler=set_lights,
    needs_context=True,
    schema={
        "name": "set_lights",
        "description": "Control the robot's LED lights.",
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["solid", "off", "pulse"],
                    "description": "Light mode.",
                },
                "brightness": {
                    "type": "number",
                    "description": "Brightness 0.0-1.0.",
                },
            },
            "required": ["mode"],
        },
    },
)

GET_LIGHTS_STATE_TOOL = Tool(
    name="get_lights_state",
    handler=get_lights_state,
    needs_context=True,
    schema={
        "name": "get_lights_state",
        "description": "Get LED light state.",
        "parameters": {
            "type": "object",
            "properties": {},
        },
    },
)

LIGHT_TOOLS = [
    SET_LIGHTS_TOOL,
    GET_LIGHTS_STATE_TOOL,
]
