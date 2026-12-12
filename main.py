#!/usr/bin/env python3
"""
Main loop for the rotobot.

This program reads the world state, waits for events, and then performs motor control on the robot and updates telemetry.
"""

import argparse
import logging
import math
import glob
import os
import signal
import sys
import threading
import time

from xrp_usb_controller import XRPController
from serial.serialutil import SerialException

import smbus2, bme680

from state.worldstate import WorldState
from state.eventloop import EventLoop, RotobotEvent

from nodes.audio_listener_node import AudioListener
from nodes.computer_vision_node import CameraWatcher
from nodes.executive_node import Executive
from nodes.navigator_node import Navigator

RUNNING = True
SERIAL_PORT = "/dev/ttyACM0"
STOP_EVENT = threading.Event()

WHEEL_TRACK_CM = 15.5     # Distance between left and right wheel centers (cm)
DRIVE_SPEED_CM_S = 30.0   # Base forward cruising speed (cm/s)
TURN_SPEED_DEG_S = 120.0   # Base rotational speed (deg/s)
FUDGE = .2
STOP_DISTANCE = 40
OBSTACLE_CLEAR_HYSTERESIS_CM = 5.0

# signal handling and logging
def signal_handler(sig, frame):
    global RUNNING
    logger.info("Stopping robot...")
    RUNNING = False
    STOP_EVENT.set()

def register_signal_handlers():
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

register_signal_handlers()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

def parse_args(argv=None):
    """ Parse commandline arguments. """
    parser = argparse.ArgumentParser(
        description="Rotobot controller."
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera device index (default: 0)",
    )
    parser.add_argument(
        "--microphone",
        type=int,
        default=0,
        help="Microphone device index (default: 0)",
    )
    parser.add_argument(
        "--speaker",
        type=int,
        default=3,
        help="Speaker device index (default: 3)",
    )
    parser.add_argument(
        "--port",
        type=str,
        default=SERIAL_PORT,
        help=f"Serial port for XRP controller (default: {SERIAL_PORT})",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolo11n.pt",
        help="Path or name of YOLO model, e.g. yolo11n.pt or yolo11n.engine (default: yolo11n.pt)",
    )
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Disable video recording to disk to save CPU cycles and maximize FPS",
    )
    parser.add_argument(
        "--forward-effort",
        type=float,
        default=0.7,
        help="Base forward effort - how fast should the robot move forward",
    )
    parser.add_argument(
        "--pivot-effort",
        type=float,
        default=0.5,
        help="Base pivot effort - how fast should the robot rotate",
    )
    parser.add_argument(
        "--llm-backend",
        type=str.lower,
        choices=["local", "openai", "gemini"],
        default=(os.environ.get("LLM_BACKEND") or "local").lower(),
        help="LLM backend for Executive ('local', 'openai', or 'gemini', default: local)",
    )
    parser.add_argument(
        "--llm-model",
        type=str,
        default=os.environ.get("LLM_MODEL"),
        help="Model name for Executive LLM (default: 'local', 'gpt-4o-mini', or 'gemini-flash-latest')",
    )
    parser.add_argument(
        "--llm-url",
        type=str,
        default=os.environ.get("LLM_URL"),
        help="Override LLM endpoint URL for Executive",
    )
    parser.add_argument(
        "--llm-api-key",
        type=str,
        default=None,
        help="API key for Executive LLM (defaults to LLM_API_KEY / provider env var)",
    )
    parser.add_argument(
        "--gemini-api-key",
        type=str,
        default=None,
        help="Gemini API key (alias for --llm-api-key when using Gemini)",
    )
    parser.add_argument(
        "-l", "--loglevel",
        type=str.upper,
        choices=["DEBUG","INFO","WARNING","ERROR","CRITICAL"],
        default="WARNING"
    )
    return parser.parse_args(argv)

def update_diagnostics(bot, imu, worldstate):
    """Update the robot diagnostics with data from the PICO and the Jetson"""
    # Query the battery level on the pico
    volts = bot.get_battery_voltage()
    if volts:
        worldstate.update_diagnostics(volts, imu['temperature'])
    else:
        logger.debug(f"Unable to query battery voltage: {volts}")

    try:
        # Get power stats from the Jetson:
        base = glob.glob("/sys/bus/i2c/drivers/ina3221/1-0040/hwmon/hwmon*")[0]
        with open(os.path.join(base, "in1_input")) as vf, \
             open(os.path.join(base, "curr1_input")) as cf:
            mv = int(vf.read())
            ma = int(cf.read())
        watts = round((mv * ma) / 1_000_000.0, 2)
        
        # Get memory usage from the Jetson:
        mem = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k,v = line.split(":", 1)
                mem[k] = int(v.split()[0])
            mem_total = mem['MemTotal']
            mem_available = mem['MemAvailable']
        
        # Get GPU and CPU usage from the Jetson:
        with open("/sys/devices/platform/17000000.gpu/load") as f:
            gpu_load_pct = int(f.read()) / 10.0
        with open("/proc/loadavg") as f:
            load_avg_1m = float(f.read().split()[0])
        
        worldstate.update_jetson_diagnostics(watts, mem_total, mem_available, gpu_load_pct, load_avg_1m)
    except Exception as e:
        logger.debug(f"Unable to read Jetson stats: {e}")
        return None

def update_environment(bme, worldstate):
    try:
        bme.get_sensor_data()
        worldstate.update_environment(bme.data.temperature, bme.data.humidity, bme.data.pressure)
    except Exception as e:
        logger.debug(f"Unable to read BME688: {e}")

def obstacle_check(nav, eventloop, dist):
    """Check to see if we are blocked by an obstacle and handle logging and eventing"""
    #TODO - this is a little jittery need to dampen the signal a bit.
    logger.debug(f"Looking for obstacle at {dist:.1f}cm ")
    if ( 0 < dist <= STOP_DISTANCE ):
        # Log or alert if we were not blocked last turn
        if not nav.get_blocked_by_obstacle():
            nav.set_blocked_by_obstacle(True)
            logger.info(f"Obstacle detected at {dist:.1f}cm ")
            e = RotobotEvent( "OBSTACLE_DETECTED",
                              {
                                  "distance_cm": round(float(dist), 2),
                                  "stop_distance_cm": STOP_DISTANCE,
                              },
                             )
            eventloop.put(e)
        return True
    elif ( dist <= 0 or dist > STOP_DISTANCE + OBSTACLE_CLEAR_HYSTERESIS_CM ):
        # We're clear - clear the flag in the navigator
        if nav.get_blocked_by_obstacle():
            nav.set_blocked_by_obstacle(False)
            logger.info(f"Obstacle cleared - distance {dist}")
            e = RotobotEvent( "OBSTACLE_CLEARED",
                              {
                                  "distance_cm": round(float(dist), 2),
                                  "stop_distance_cm": STOP_DISTANCE,
                              },
                             )
            eventloop.put(e)
        return False
    # We're between STOP_DISTANCE and OBSTACLE_CLEAR_HYSTERESIS_CM.
    return True

def twist(bot, linear_cm_s: float, angular_deg_s: float):
    """Drive the robot at a target linear (cm/s) and angular (deg/s) velocity.

    Uses standard ROS sign convention: positive linear_cm_s drives forward,
    and positive angular_deg_s rotates counter-clockwise (left).
    """
    if linear_cm_s == 0.0 and angular_deg_s == 0.0:
        bot.drive_stop()
        return

    angular_rad_s = math.radians(angular_deg_s)
    turn_cm_s = (angular_rad_s * WHEEL_TRACK_CM) / 2.0
    left_speed = round(linear_cm_s - turn_cm_s, 3)
    right_speed = round(linear_cm_s + turn_cm_s, 3)
    bot.drive_speed(left_speed, right_speed)

def motor_control_loop(bot, worldstate, nav, bme, eventloop=None):
    """ Motor Control Loop. """
    ws = worldstate
    nav = nav
    loop_count = 0
    while RUNNING and not STOP_EVENT.is_set():
        loop_count += 1
        
        # Start by updating the world state.
        dist = bot.read_rangefinder()
        logger.debug(f"Rangefinder distance: {dist}cm")
        ws.update_rangefinder(dist)
        imu = bot.read_imu()
        logger.debug(f"IMU Stats: {imu}")
        ws.update_orientation(imu['heading'], imu['yaw'], imu['pitch'], imu['roll'])
        left_dist = bot.get_left_encoder_position()
        logger.debug(f"Left Distance: {left_dist}")
        right_dist = bot.get_right_encoder_position()
        logger.debug(f"Right Distance: {right_dist}")
        ws.update_odometry(left_dist, right_dist, imu['heading'])
        # Only update the diagnostics every 10th run
        if loop_count % 50 == 0:
            update_diagnostics(bot, imu, ws)
            if bme:
                update_environment(bme, ws)
            loop_count = 0

        # Compute target velocity (linear cm/s, angular deg/s) from current behavior
        if ws.behavior == "TRACKING":
            linear_cm_s, angular_deg_s = track_person(ws)
        elif ws.behavior == "FOLLOWING":
            linear_cm_s, angular_deg_s = follow_person(ws)
        elif ws.behavior == "DRIVING":
            linear_cm_s = nav.target_linear_velocity
            angular_deg_s = nav.target_angular_velocity
        elif ws.behavior == "TURNING":
            linear_cm_s, angular_deg_s = turn(ws, nav, eventloop)
        else:
            linear_cm_s, angular_deg_s = 0.0, 0.0

        # Override forward motion if obstacle - "Safety second!"
        if(obstacle_check(nav, eventloop, dist)):
            # Only block forward motion - allow backward motion to clear the obstacle
            if linear_cm_s > 0.0:
                linear_cm_s = 0.0

        twist(bot, linear_cm_s, angular_deg_s)
        STOP_EVENT.wait(0.02)
    return

def turn(worldstate, nav, eventloop=None):
    """Turn to the target heading and then go IDLE."""
    ws = worldstate
    nav = nav
    behavior, perception, odometry, diagnostics, orientation = ws.get_snapshot()
    # TODO - should have a timeout in case we never make the turn
    if behavior != "TURNING":
        return 0.0, 0.0

    # See if we're at the target heading (shortest signed angular difference in [-180, 180))
    signed_error = (nav.target_heading - orientation.heading + 180.0) % 360.0 - 180.0
    error_x = abs(signed_error)
    if error_x < nav.target_heading_tol:
        # We're here! Go IDLE
        ws.update_behavior('IDLE')
        if eventloop is not None:
            eventloop.put(
                RotobotEvent(
                    "DRIVING_STOPPED",
                    {
                        "reason": "arrived",
                        "behavior": ws.behavior,
                        "heading_deg": round(orientation.heading, 2),
                    },
                )
            )
        return 0.0, 0.0

    angular_velocity = 0.0
    # Angular velocity should have already been set by the executive.
    # If it wasn't, just use the default
    if nav.target_angular_velocity == 0.0:
        angular_velocity = TURN_SPEED_DEG_S if signed_error >= 0.0 else -TURN_SPEED_DEG_S
    else:
        angular_velocity = nav.target_angular_velocity

    if error_x < 45:
        # Slow down as we get near.
        angular_velocity *= error_x / 45

    return 0.0, angular_velocity

def track_person(worldstate):
    """Return target (linear_cm_s, angular_deg_s) to pivot toward a person."""
    behavior, perception, odometry, diagnostics, orientation = worldstate.get_snapshot()
    if behavior != "TRACKING" or perception.target_label != "person":
        return 0.0, 0.0

    offset_x = perception.target_error_x
    logger.info(f"tracking person at {offset_x}")
    if abs(offset_x) < FUDGE:
        # No need to strain if we're close to the center
        return 0.0, 0.0

    # Positive offset_x means target is on the right -> turn clockwise (negative angular velocity)
    angular_deg_s = -TURN_SPEED_DEG_S * offset_x
    return 0.0, angular_deg_s

def follow_person(worldstate):
    """Return target (linear_cm_s, angular_deg_s) to follow a person or search if lost."""
    behavior, perception, odometry, diagnostics, orientation = worldstate.get_snapshot()
    if behavior != "FOLLOWING":
        return 0.0, 0.0

    dist = perception.obstacle_distance_cm
    offset_x = perception.target_error_x
    last_error_x = perception.target_last_error_x
    logger.info(f"following person at {offset_x}")

    if 0 < dist <= STOP_DISTANCE:
        return 0.0, 0.0

    if perception.target_label == "person":
        logger.debug(f"Following person. error_x is {offset_x}")
        if abs(offset_x) <= FUDGE:
            # Target is in the middle - drive straight ahead
            return DRIVE_SPEED_CM_S, 0.0
        # Steer proportionally toward the person while driving forward
        angular_deg_s = -TURN_SPEED_DEG_S * offset_x
        return DRIVE_SPEED_CM_S, angular_deg_s

    # No person in frame: pivot slowly in the direction last seen
    logger.debug(f"Lost person. Last error_x was {last_error_x}")
    search_turn_deg_s = TURN_SPEED_DEG_S * 0.5
    if last_error_x <= 0:
        return 0.0, search_turn_deg_s
    return 0.0, -search_turn_deg_s

def main():
    """ Main loop """

    # Parse commandline arguments
    args = parse_args()

    # Set LogLevel in the root logger
    logging.getLogger().setLevel(args.loglevel)

    logger.info("Starting main thread.")

    # Initialize the BME688
    bme = False
    try:
        bus = smbus2.SMBus(7)
        bme = bme680.BME680(0x77, i2c_device=bus)
    except Exception as e:
        logger.info(f"Unable to initialize the BME688: {e}")

    # Initialize the World State
    worldstate = WorldState()
    nav = Navigator()
    
    # Make sure we're not driving anywhere
    nav.set_target_angular_velocity(0)
    nav.set_target_linear_velocity(0)
    
    # Start the Event Loop
    eventloop = EventLoop()
    start_event = RotobotEvent("PROGRAM_START")
    eventloop.put(start_event)

    # Initialize the Audio Listener Thread
    audiolistener = AudioListener(eventloop, args.microphone)

    # Initialize the Computer Vision Thread
    camerawatcher = CameraWatcher(eventloop, args.camera, worldstate)

    # TODO: Initialize the Telemetry Thread

    # Start the brains of the operation.
    executive = Executive(
        eventloop,
        worldstate,
        nav,
        args.speaker,
        llm_url=args.llm_url,
        llm_backend=args.llm_backend,
        llm_model=args.llm_model,
        gemini_api_key=args.gemini_api_key,
        llm_api_key=args.llm_api_key,
    )

    try:
        audiolistener.start()
        camerawatcher.start()
        executive.start()

        # Re-register signal handlers in case a library modified them
        register_signal_handlers()
        
        with XRPController(port=args.port) as bot:
            try:
                motor_control_loop(bot, worldstate, nav, bme, eventloop=eventloop)
            except KeyboardInterrupt:
                logger.info("Interrupted by user.")
            finally:
                logger.info("\nShutting down: stopping motors and turning off LED...")
                try:
                    bot.drive_stop()
                    bot.led_off()
                except Exception as e:
                    logger.warning(f"Warning during motor stop: {e}")
    except SerialException as se:
        logger.error(f"Unable to communicate with robot on port {args.port}: {se}")
    finally:
        logger.info("Stopping nodes")
        workers = [w for w in (audiolistener, camerawatcher, executive) if w is not None]
        for worker in workers:
            worker.stop()
        for worker in workers:
            if worker.is_alive():
                worker.join(timeout=5.0)
                if worker.is_alive():
                    logger.warning(f"{worker.__class__.__name__} did not exit within timeout.")
        logger.info("Shutdown complete.")

if __name__ == '__main__':
    main()
