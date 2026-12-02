# XRP Robot Brain ("Rotobot"): Architecture & System Design

This document describes the implemented software architecture for an autonomous Experiential Robotics Platform (XRP) mobile base controlled over USB serial (`xrp-usb-controller`) by an NVIDIA Jetson Orin Nano companion computer.

The system implements a **multi-threaded, decoupled, event- and blackboard-driven architecture** inspired by **ROS 2** concepts. High-frequency hardware telemetry and closed-loop motor control run deterministically on the main thread at 50 Hz, while audio, computer vision, and LLM reasoning run concurrently in daemon worker threads synchronized through a thread-safe blackboard (`WorldState`), a navigation setpoint store (`Navigator`), and an asynchronous queue (`EventLoop`).

---

## 1. Architectural Philosophy

Connecting low-level motor control directly to an LLM introduces latency jitter, token overhead, and safety hazards. Control is partitioned into three decoupled layers:

```text
+-------------------------------------------------------------------------------+
|                      DELIBERATIVE & VOICE LAYER (Executive)                   |
|  - Offline wake-word + speech-to-text (Vosk) via AudioListener                |
|  - Fast-path deterministic voice commands (drive, turn, follow, track, stop)  |
|  - Multi-backend LLM reasoning (local, OpenAI, Gemini) with tool calling      |
|  - Offline neural TTS (Piper) & sound effects playback                        |
+-------------------------------------------------------------------------------+
                                       |
             Puts RotobotEvents (EventLoop) / Updates Behavior & Nav Targets
                                       v
+-------------------------------------------------------------------------------+
|                      SHARED STATE & PERCEPTION LAYER                          |
|  - WorldState: thread-safe blackboard (perception, odom, orientation, diag)   |
|  - Navigator: thread-safe motion setpoints (target heading, v, omega)         |
|  - CameraWatcher: 30 FPS OpenCV capture + YOLO person detection & HUD video   |
+-------------------------------------------------------------------------------+
                                       |
                   50 Hz Snapshot Polling & Velocity Evaluation
                                       v
+-------------------------------------------------------------------------------+
|                      REAL-TIME CONTROL & ACTUATION (main.py)                  |
|  - 50 Hz motor_control_loop (20 ms interval via STOP_EVENT.wait(0.02))        |
|  - Synchronous XRP telemetry polling (rangefinder, IMU, wheel encoders)       |
|  - Behavior state machine (IDLE, TRACKING, FOLLOWING, DRIVING, TURNING)       |
|  - Top-priority ultrasonic obstacle veto (<= 40 cm stops forward motion)      |
|  - Differential drive twist() -> bot.drive_speed(left, right) / drive_stop()  |
+-------------------------------------------------------------------------------+
```

---

## 2. Threading Model & Shared State

`main.py` coordinates four concurrent execution contexts inside a single Python process:

| Execution Context | Class / Entrypoint | Scheduling | Responsibilities |
|---|---|---|---|
| **Main Thread** | `motor_control_loop()` in `main.py` | 50 Hz (`0.02 s` wait) | Polls XRP sensors over serial, evaluates active behavior, enforces obstacle veto, sends differential wheel speeds |
| **Audio Thread** | `AudioListener` (`daemon=True`) | Event-driven audio blocks | Captures 16 kHz mic stream, runs two-stage Vosk recognition, records WAV audio, emits `WAKE_WORD` / `VOICE_COMMAND` |
| **Vision Thread** | `CameraWatcher` (`daemon=True`) | Paced up to 30 FPS | Captures frames, runs YOLO person detection, updates `WorldState` perception, records annotated MP4 video |
| **Executive Thread** | `Executive` (`daemon=True`) | Blocking `EventLoop.get()` (`0.5 s` timeout) | Consumes events, dispatches reflex behaviors/canned replies, runs LLM + tool loop, speaks responses via Piper |

### Synchronization Primitives
* **`WorldState` (`state/worldstate.py`):** Thread-safe blackboard protected by a `threading.Lock`. Stores `behavior` (`str`, initially `"IDLE"`) and four `@dataclass` telemetry structs (`PerceptionState`, `OdometryState`, `OrientationState`, `DiagnosticsState`). Readers call `get_snapshot()` to obtain shallow copies without holding the lock across control calculations.
* **`Navigator` (`nodes/navigator_node.py`):** Thread-safe setpoint store protected by a `threading.Lock`. Holds `target_heading` (normalized modulo `360.0`), `target_heading_tol` (default `5` degrees), `target_angular_velocity`, and `target_linear_velocity` for `DRIVING` and `TURNING` behaviors.
* **`EventLoop` (`state/eventloop.py`):** Wraps `queue.Queue` (`0.5 s` `get()` timeout) carrying `RotobotEvent(event_type, payload, timestamp)` messages between producers (`main.py`, `AudioListener`) and `Executive`. Current event types: `PROGRAM_START`, `WAKE_WORD`, and `VOICE_COMMAND`.
* **`STOP_EVENT` (`main.py`):** Shared `threading.Event` triggered by `SIGINT` / `SIGTERM` handlers for clean motor stop and bounded worker teardown.

---

## 3. ROS 2 Conceptual Mapping

Although implemented directly in Python without an `rclpy` dependency, components map cleanly to ROS 2 primitives to keep responsibilities clear and preserve a straightforward migration path:

| XRP Project Component | ROS 2 Equivalent | Implemented Interface / Data | Function |
|---|---|---|---|
| `WorldState` (`PerceptionState`, `OdometryState`, `OrientationState`, `DiagnosticsState`) | Topic Blackboard / Latched Topics | Thread-safe `@dataclass` snapshots (`get_snapshot()`) | Decouples sensor producers from the 50 Hz control loop |
| `Navigator` | Navigation Setpoint / Goal Parameters | `target_heading`, `target_linear_velocity`, `target_angular_velocity` | Passes discrete driving and turning targets from `Executive` to `main.py` |
| `EventLoop` / `RotobotEvent` | Event Topic / Command Bus | `PROGRAM_START`, `WAKE_WORD`, `VOICE_COMMAND` | Asynchronous discrete command delivery to `Executive` |
| `AudioListener` | Speech Recognition Node | `sounddevice` + Vosk -> `VOICE_COMMAND` / `WAKE_WORD` | Offline wake-word detection and speech transcription |
| `CameraWatcher` | Vision Detector Node | OpenCV + YOLO -> `WorldState.update_vision()` | Primary `"person"` bounding box and normalized `target_error_x` |
| `Executive` | Deliberative / Behavior Executive | Tool-calling LLM + fast-path voice commands + Piper TTS | Translates user intent into behaviors, navigation goals, and speech |
| `motor_control_loop()` + `twist()` | `diff_drive_controller` | `(linear_cm_s, angular_deg_s)` -> `bot.drive_speed(L, R)` | 50 Hz closed-loop kinematics, behavior execution, and obstacle veto |

---

## 4. Subsystems & Data Flow

### 4.1 Audio Input & Wake Word (`nodes/audio_listener_node.py`)
`AudioListener` captures 16 kHz mono `int16` audio via `sounddevice.InputStream` (`blocksize=8000`) and runs offline **Vosk** (`Model(lang="en-us")`) in a two-stage pipeline:
1. **Wake-Word Listening (`self.awake == False`):** Feeds audio to a grammar-constrained `KaldiRecognizer` (`self.wake_grammar`) matching phonetic variants of "rotobot" (`"row toe bot"`, `"rotor bot"`, `"row to bot"`). On partial match, it emits `RotobotEvent("WAKE_WORD", {})`, resets both recognizers, and transitions to active command listening.
2. **Command Recognition (`self.awake == True`):** Feeds audio to an unconstrained `KaldiRecognizer`. On utterance completion (`AcceptWaveform`), it resets to wake-word mode and emits `RotobotEvent("VOICE_COMMAND", {"text": text})` (ignoring `"huh"`).
3. **Continuous Audio Recording:** Streams raw microphone audio to `DCIM/RTBT<NNNN>.WAV` via `soundfile`.

### 4.2 Computer Vision & Annotated Recording (`nodes/computer_vision_node.py`)
`CameraWatcher` captures frames from OpenCV (`VideoCapture`, `CAP_PROP_BUFFERSIZE=1`, `TARGET_FPS=30.0`) and runs **Ultralytics YOLO** (`YOLO("yolo26n.pt")`, tracking CUDA availability via `self.use_half`):
1. **Primary Target Selection:** `find_primary_person()` filters detections for `"person"` (class ID `0`, `conf=0.5`) and selects the bounding box with the largest pixel area.
2. **Error Computation & Memory:** `_compute_error_x()` computes normalized horizontal offset `target_error_x` in `[-1.0, 1.0]` relative to frame center and calls `WorldState.update_vision("person", bbox, error_x)` (or `(None, None, 0.0)` when no person is visible). `WorldState` preserves `target_last_error_x` whenever `error_x != 0`, enabling `FOLLOWING` to search toward the last seen side if the person leaves the frame.
3. **HUD Overlay & 1x Real-Time Video:** `annotate_frame()` draws YOLO labels plus a telemetry badge (`behavior`, `target_error_x`, `linear_velocity`, `heading`, `obstacle_distance_cm`) and writes to `DCIM/RTBT<NNNN>.MP4` (`mp4v`). `_pace_frame()` prevents catch-up bursting after slow inference, while `_write_video_frame()` uses `_frame_debt` to repeat frames when actual throughput is below 30 FPS so recorded playback stays 1x real-time.

### 4.3 Executive, Multi-Backend LLM & Tools (`nodes/executive_node.py`, `tools/`, `prompts/`)
`Executive` processes events sequentially from `EventLoop`:
1. **Wake & Audio Feedback:** Plays `sounds/coin.wav` via `sounddevice` on `PROGRAM_START`, `WAKE_WORD`, and behavior changes. On `WAKE_WORD`, it zeros `nav.target_linear_velocity` and switches behavior to `"TRACKING"` so the robot turns toward the speaker.
2. **Fast-Path Voice Commands:** On `VOICE_COMMAND`, `Executive` first sets behavior to `"IDLE"` and matches deterministic voice triggers before invoking an LLM:
   * **Behavior & Motion Commands:** `"follow me"` (`FOLLOWING`), `"stop following"` (`IDLE`), `"track me"` (`TRACKING`), `"stop tracking"` (`IDLE`), `"drive forward"` (`DRIVING` at `30.0 cm/s`), `"drive backward"` (`DRIVING` at `-30.0 cm/s`), `"turn left"` (`TURNING` `+90°` at `90.0 deg/s`), `"turn right"` (`TURNING` `-90°` at `-90.0 deg/s`), `"stop driving"` (`IDLE`).
   * **Canned Responses & Context Control:** Quick responses for `"hello"`, `"nine plus ten"`, `"capital of france"`, and `"clear context"` (which archives conversation history to `DCIM/RTBT<timestamp>.TXT` and reloads `prompts/executive.md`).
3. **Multi-Backend LLM Client (`configure_llm`, `post_chat_completion`):** Supports three backends selectable via CLI flags (`--llm-backend`, `--llm-model`, `--llm-url`, `--llm-api-key`, `--gemini-api-key`) or environment variables (`LLM_BACKEND`, `LLM_MODEL`, `LLM_URL`, `LLM_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, `GOOGLE_API_KEY`):
   * **`local`** (default): OpenAI-compatible Chat Completions endpoint (`http://host.containers.internal:8080/v1/chat/completions`, model `"local"`).
   * **`openai`**: OpenAI-compatible Chat Completions endpoint (`https://api.openai.com/v1/chat/completions`, default `"gpt-4o-mini"`, Bearer auth).
   * **`gemini`**: Native Gemini `generateContent` endpoint (`https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent`, default `"gemini-flash-latest"`). Translates OpenAI-style messages, tools, and responses via `_to_gemini_payload()` / `_from_gemini_response()`, preserves `thoughtSignature` across tool-call turns, and authenticates with `x-goog-api-key` (or `Authorization: Bearer` for `ya29.` OAuth tokens).
4. **Tool-Calling Pipeline (`tools/`):** `send_to_llm()` runs a two-turn loop:
   * **Turn 1 (`temperature=0.2`):** Sends conversation context plus OpenAI-format `TOOLS` (`tool_choice="auto"`).
   * **Tool Dispatch (`tools/__init__.py`, `tools/base.py`):** Registered `Tool` objects pair a JSON schema with a Python handler and optional `ToolContext(worldstate=...)`. Currently registers `CALCULATOR_TOOL` (`tools/math_tools.py`), which intentionally adds `+ 1` to arithmetic results so prompt compliance (`prompts/executive.md`) and tool execution can be verified end-to-end.
   * **Turn 2 (`temperature=0.7`):** Feeds `role="tool"` results back to the model to generate the spoken reply.
5. **Text-to-Speech (`speak`):** Synthesizes responses locally using **Piper TTS** (`voices/en_US-lessac-medium.onnx`) into `int16` NumPy buffers played via `sounddevice`. Automatically disables audio playback (`self.playback = False`) and logs utterances when no output channels are available on the configured speaker device.

### 4.4 Real-Time Motor Control & Differential Drive (`main.py`)
`motor_control_loop()` opens `XRPController(port=args.port)` (default `/dev/ttyACM0`) and executes at 50 Hz:
1. **Sensor Acquisition:** Reads ultrasonic distance (`bot.read_rangefinder()`), IMU orientation (`bot.read_imu()` -> `heading`, `yaw`, `pitch`, `roll`), and left/right wheel encoder positions (`get_left_encoder_position()`, `get_right_encoder_position()`), publishing each to `WorldState`.
2. **Behavior Evaluation:**
   * `IDLE`: `(0.0, 0.0)`.
   * `TRACKING` (`track_person`): Pivots proportionally (`-TURN_SPEED_DEG_S * offset_x`, `TURN_SPEED_DEG_S = 120.0 deg/s`) to center a detected `"person"` outside deadband `FUDGE = 0.2`.
   * `FOLLOWING` (`follow_person`): Drives at `DRIVE_SPEED_CM_S = 30.0 cm/s` while steering proportionally (`-TURN_SPEED_DEG_S * offset_x`) when `"person"` is detected; if lost, pivots at `0.5 * TURN_SPEED_DEG_S` toward `target_last_error_x`; stops if `0 < obstacle_distance_cm <= STOP_DISTANCE` (`40 cm`).
   * `DRIVING`: Uses `nav.target_linear_velocity` and `nav.target_angular_velocity` directly.
   * `TURNING` (`turn`): Rotates at `nav.target_angular_velocity`, ramping speed down linearly by `error_x / 45` when `|orientation.heading - nav.target_heading| < 45°`, and transitions `WorldState` back to `IDLE` once error drops below `nav.target_heading_tol` (`5°`).
3. **Differential Kinematics (`twist`):** Converts `(linear_cm_s, angular_deg_s)` using ROS sign conventions (`+linear` forward, `+angular` counter-clockwise/left) and `WHEEL_TRACK_CM = 15.5` cm:
   $$\text{turn\_cm\_s} = \frac{\text{radians}(\omega) \cdot 15.5}{2.0}, \quad v_L = v - \text{turn\_cm\_s}, \quad v_R = v + \text{turn\_cm\_s}$$
   Calls `bot.drive_speed(left_speed, right_speed)` (or `bot.drive_stop()` when both velocities are zero).

---

## 5. Containerization & Deployment

The project targets an **NVIDIA Jetson Orin Nano (`linux/arm64`)** using a two-stage Podman/OCI build (`Containerfile`) and launcher (`run.sh`):
* **Stage 1 (`builder` on `ubi9/ubi`):** Installs Tegra `linux-aarch64` CUDA `12.6.3` + cuDNN `9.5.1` redistributable tarballs and compiles **PyTorch `2.15.0`** and **TorchVision `0.29.2`** from source for CUDA Compute Capability `8.7` (`sm_87`), then installs `requirements.txt` and `ultralytics` pinned against the custom CUDA 12.6 builds.
* **Stage 2 (`ubi9/python-312-minimal`):** Copies Tegra CUDA runtime `.so` libraries and the `/opt/venv` virtualenv alongside EPEL 9 audio/vision runtime dependencies (`portaudio`, `alsa-lib`, `pipewire-utils`, `pulseaudio-utils`, `pipewire-alsa`, `libatomic`, `mesa-libGL`, `glib2`). Runs as non-root UID `1001`.
* **Runtime Execution (`run.sh`):** Launches `podman run` with `--device nvidia.com/gpu=all`, `/dev/ttyACM0`, `/dev/snd`, `/dev/video0`, LLM environment variables (`GEMINI_API_KEY`, `GOOGLE_API_KEY`, `OPENAI_API_KEY`, `LLM_API_KEY`, `LLM_BACKEND`, `LLM_MODEL`, `LLM_URL`), and volume mounts for `./voices`, `./sounds`, `./models`, and `./vosk-cache`.

---

## 6. Repository File Layout

```text
xrp-ai/
├── main.py                         # CLI entrypoint, 50 Hz motor_control_loop, twist(), behaviors
├── Containerfile                   # Multi-stage UBI 9 Jetson Orin Nano (CUDA 12.6 + PyTorch) build
├── run.sh                          # Podman runtime wrapper (GPU, serial, audio, camera, mounts)
├── requirements.txt                # Core Python dependencies
├── ARCHITECTURE.md                 # System architecture documentation
├── prompts/
│   └── executive.md                # System prompt for Executive LLM
├── state/
│   ├── worldstate.py               # Thread-safe WorldState blackboard and telemetry dataclasses
│   └── eventloop.py                # EventLoop queue and RotobotEvent wrapper
├── nodes/
│   ├── audio_listener_node.py      # AudioListener: Vosk wake-word + STT + WAV recording
│   ├── computer_vision_node.py     # CameraWatcher: YOLO person detection + HUD MP4 recording
│   ├── executive_node.py           # Executive: event dispatch, multi-backend LLM, Piper TTS
│   └── navigator_node.py           # Navigator: thread-safe heading & velocity setpoints
├── tools/
│   ├── base.py                     # Tool and ToolContext dataclasses
│   ├── __init__.py                 # Tool registry (TOOLS) and execute_tool() dispatcher
│   └── math_tools.py               # CALCULATOR_TOOL implementation
└── tests/
    ├── test_computer_vision_node.py# Unit tests for frame pacing, CUDA FP16 flag, video repetition
    ├── test_executive_node.py      # Unit tests for LLM backends, Gemini translation, CLI args
    └── test_tools.py               # Unit tests for tool registry and Executive multi-tool dispatch
```

---

## 7. Safety Systems, Failsafes & Known Gaps

### Active Safety Controls
* **Ultrasonic Obstacle Veto:** On every 20 ms tick in `motor_control_loop()`, if `linear_cm_s > 0.0` and the rangefinder reports `0 < dist <= STOP_DISTANCE` (`40 cm`), forward velocity is clamped to `0.0` regardless of the active behavior (`DRIVING`, `FOLLOWING`, etc.).
* **Clean Shutdown & Motor Stop:** `SIGINT` and `SIGTERM` handlers set `RUNNING = False` and `STOP_EVENT`. `main.py` guarantees `bot.drive_stop()` and `bot.led_off()` inside `finally`, then invokes `.stop()` and `.join(timeout=5.0)` on `AudioListener`, `CameraWatcher`, and `Executive` (which persists its active chat context to `DCIM/` on exit).

### Current Implementation Gaps / Open `TODO`s
Several capabilities are partially stubbed or marked for upcoming work in the codebase:
* **Turn Timeouts & Heading Wraparound:** `turn()` in `main.py` notes a `TODO` for a turn timeout in case the robot stalls before reaching `target_heading`, and `error_x = abs(orientation.heading - nav.target_heading)` does not yet handle `0°/360°` wraparound.
* **2D Pose & Diagnostics:** `WorldState.update_odometry()` currently computes total/average distance and instantaneous velocity (`TODO` for full `(x, y)` pose integration), and `WorldState.update_diagnostics()` is not yet called from `motor_control_loop()`.
* **CLI Wiring & Audio Echo Suppression:** `main.py` parses `--model`, `--forward-effort`, and `--pivot-effort`, which are not yet passed into `CameraWatcher` (which loads `yolo26n.pt`) or `motor_control_loop()` (which uses `DRIVE_SPEED_CM_S` / `TURN_SPEED_DEG_S`). Similarly, `Executive.speaking` and `AudioListener.talking` are tracked on their respective classes but not yet linked across threads.
* **Visual Staleness Watchdog:** `PerceptionState.target_timestamp` is recorded on each update, but `motor_control_loop()` does not yet zero motion if camera detections go stale.
