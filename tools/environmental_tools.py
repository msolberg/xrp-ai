from typing import Any, Dict

from tools.base import Tool, ToolContext

def _require_context(ctx: ToolContext) -> None:
    """Ensure WorldState is present on the tool context."""
    if ctx is None or ctx.worldstate is None:
        raise RuntimeError("Environment tools require worldstate ToolContext.")

def get_environment(ctx: ToolContext) -> Dict[str, Any]:
    """Return current WorldState environmental data."""
    _require_context(ctx)
    environment = ctx.worldstate.get_environment()
    return {
        "environment": {
            "air_temperature_c": round(environment.air_temperature_c, 2),
            "air_humidity_pct": round(environment.air_humidity_pct, 2),
            "air_pressure_hpa": round(environment.air_pressure_hpa, 2),
            }
        }

ENVIRONMENT_TOOL = Tool(
    name="get_environment",
    handler=get_environment,
    needs_context=True,
    schema={
        "name": "get_environment",
        "description": "Returns the air temperature, humidity, and pressure from the BME688 sensor on the robot.",
        "parameters": {
            "type": "object",
            "properties": {},
        },
    },
)
