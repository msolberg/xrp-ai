# xrp-ai ("Rotobot")

`xrp-ai` is an autonomous companion brain for the [Experiential Robotics Platform (XRP)](https://experientialrobotics.org/) mobile robot. Running on an NVIDIA Jetson Orin Nano over USB serial, it combines offline speech recognition, GPU-accelerated person detection, multi-backend LLM tool calling, offline neural text-to-speech, and a 50 Hz differential-drive motor control loop.

See [ARCHITECTURE.md](ARCHITECTURE.md) for a detailed breakdown of the threading model, state management, subsystems, and safety controls.

## Features

- **Offline Wake-Word & Speech-to-Text (`Vosk`):** Listens continuously for the wake word (`"rotobot"`) and transcribes spoken commands without cloud audio dependencies.
- **Person Tracking & Following (`Ultralytics YOLO`):** Detects people at up to 30 FPS, pivots to center the primary person in view (`TRACKING`), or drives while steering and searching (`FOLLOWING`).
- **Voice-Controlled Driving & Turning:** Supports deterministic voice commands for driving forward/backward and 90° IMU-guided left/right turns.
- **50 Hz Real-Time Control & Obstacle Avoidance:** Polls ultrasonic rangefinder, IMU, and wheel encoders over `xrp-usb-controller` and blocks forward motion within `40 cm` of obstacles.
- **Multi-Backend LLM & Tool Calling:** Connects to a local OpenAI-compatible server, OpenAI, or Google Gemini (`generateContent`), with tool execution (`tools/`) and customizable system instructions (`prompts/executive.md`).
- **Offline Text-to-Speech (`Piper`):** Synthesizes spoken responses locally through `sounddevice` (and falls back cleanly to logging when no speaker is attached).
- **Session Recording (`DCIM/`):** Records raw microphone WAV audio, HUD-annotated MP4 video, and JSON conversation transcripts.

---

## Requirements

### Hardware

- **Robot Base:** Experiential Robotics Platform (XRP) mobile robot with RP2040 controller, wheel encoders, IMU, and HC-SR04 ultrasonic rangefinder connected via USB serial (default `/dev/ttyACM0`).
- **Companion Computer:** NVIDIA Jetson Orin Nano (`linux/arm64`) for the provided container build (CUDA `sm_87`), or a Linux host with Python 3.9+ and USB/audio/camera access for local development.
- **Mounts** STL files are [here](cad). I tried to make a snap on mount for the Jetson, but it just wasn't resilient enough for driving around and bumping into things. You'll want to add three screws to hold the bottom of the mount [here](cad/orin-mount.stl) to the XRP chassis - I drilled small holes in mine. There's a battery sled [here](cad/battery_sled.stl) that can be adjusted to the size of your battery for the Jetson.
- **Peripherals:**
  - USB webcam (`/dev/video0`, index `0` by default)
  - USB/system microphone (index `0` by default). I use the one on my webcam.
  - Speaker / audio output device (index `3` by default; optional—if unavailable, speech is logged instead of played). I typically use a battery-powered bluetooth speaker and [run.sh](run.sh) passes pulseaudio and pipewire into the container.
  - BME688 - BME688 from Adafruit (Product ID: 5046) plugged into the I2C bus on the Orin Nano.
  - It's an XRP, so you can snap on just about anything. I really like the headlights [here](https://www.printables.com/model/924285-led-flashlight-for-the-xrp-robotic-kit) and the crossbow [here](https://www.printables.com/model/927561-nerf-crossbow-xrp)

### Software & Runtime Assets

- **Containerized Deployment (Recommended for Jetson):**
  - `podman` with NVIDIA Container Toolkit / CDI GPU support (`nvidia.com/gpu=all`)
- **Local Python Deployment:**
  - Python 3.12 (recommended; matches `Containerfile`)
  - System libraries for audio and video (`portaudio`, `alsa-lib`, `pipewire-alsa`, `mesa-libGL`, `glib2`, `libatomic`)
  - Python packages in `requirements.txt`:
    - `xrp-usb-controller >= 0.3.0`
    - `sounddevice`, `soundfile`
    - `vosk`
    - `piper-tts`
    - `numpy`
    - `opencv-python`
    - `ultralytics` (along with `torch` and `torchvision`)
- **Runtime Asset Files (not included in git):**
  - **Piper Voice Model:** `voices/en_US-lessac-medium.onnx` (Piper TTS voice model)
  - **Sound Effects:** `sounds/coin.wav` (played on startup, wake word, and behavior transitions)
  - **YOLO Weights:** `yolo26n.pt` (loaded by `CameraWatcher`)
  - **Vosk English Model:** `en-us` model (downloaded/cached in `~/.cache/vosk` or `./vosk-cache` in container runs)
  - **LLM Endpoint / API Key (if using LLM responses):**
    - `local`: OpenAI-compatible server (default `http://host.containers.internal:8080/v1/chat/completions`)
    - `openai`: OpenAI-compatible API key (`OPENAI_API_KEY` or `LLM_API_KEY`)
    - `gemini`: Gemini API key (`GEMINI_API_KEY`, `GOOGLE_API_KEY`, or `LLM_API_KEY`)

---

## Installation

### 1. Clone the Repository and Prepare Asset Directories

```bash
git clone <repository-url>
cd xrp-ai
mkdir -p voices sounds models vosk-cache DCIM
```

Place your runtime assets in those directories:
- `voices/en_US-lessac-medium.onnx` (Piper TTS voice model)
- `sounds/coin.wav`
- `models/` (optional/mounted model directory for container runs; `CameraWatcher` loads `yolo26n.pt` from the working directory or Ultralytics model path)
- `vosk-cache/` (cached Vosk `en-us` speech model)

### 2A. Container Build & Setup (Jetson Orin Nano)

The `Containerfile` performs a multi-stage RHEL UBI 9 build that installs Tegra CUDA `12.6.3` + cuDNN `9.5.1`, compiles PyTorch `2.15.0` and TorchVision `0.29.2` from source for `sm_87`, and packages a minimal Python 3.12 runtime image:

```bash
podman build -t xrp-ai:latest -f Containerfile .
```

> **Note:** Building PyTorch and TorchVision from source on a Jetson takes significant time and disk space. You can tune parallelism with `--build-arg MAX_JOBS=4`.

### 2B. Local Python Environment (Alternative)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Ensure `torch` and `torchvision` are installed for your CPU/GPU platform and that your user has permissions for `/dev/ttyACM0`, `/dev/video0`, and audio devices.

---

## Usage

### Running with Podman (`run.sh`)

`run.sh` launches `xrp-ai:latest` with GPU, serial, audio, and camera passthrough, mounts `./voices`, `./sounds`, `./models`, and `./vosk-cache`, and forwards LLM environment variables:

```bash
# Default local LLM backend
./run.sh

# Example using Google Gemini
export GEMINI_API_KEY="your-api-key"
./run.sh --llm-backend gemini --llm-model gemini-flash-latest

# Example using OpenAI or an OpenAI-compatible endpoint
export OPENAI_API_KEY="your-api-key"
./run.sh --llm-backend openai --llm-model gpt-4o-mini
```

### Running Locally

Make sure `DCIM/` exists in the repository root, then run:

```bash
python main.py --loglevel INFO
```

### Command-Line Options

| Flag | Default | Description |
|---|---|---|
| `--camera` | `0` | OpenCV camera device index |
| `--microphone` | `0` | `sounddevice` input device index |
| `--speaker` | `3` | `sounddevice` output device index |
| `--port` | `/dev/ttyACM0` | Serial port for the XRP RP2040 controller |
| `--model` | `yolo11n.pt` | YOLO model name/path CLI option |
| `--no-video` | `False` | Disable recording video to disk |
| `--forward-effort` | `0.7` | Base forward effort CLI option |
| `--pivot-effort` | `0.5` | Base pivot effort CLI option |
| `--llm-backend` | `LLM_BACKEND` or `local` | LLM backend: `local`, `openai`, or `gemini` |
| `--llm-model` | `LLM_MODEL` or backend default | Model name (`local`, `gpt-4o-mini`, or `gemini-flash-latest`) |
| `--llm-url` | `LLM_URL` or backend default | Override LLM API endpoint URL |
| `--llm-api-key` | `None` | API key for the selected LLM backend |
| `--gemini-api-key` | `None` | Gemini API key (alias for `--llm-api-key` with `gemini`) |
| `-l`, `--loglevel` | `WARNING` | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`) |

Supported environment variables: `LLM_BACKEND`, `LLM_MODEL`, `LLM_URL`, `LLM_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, and `GOOGLE_API_KEY`.

### Voice Commands

1. Say the wake word **"rotobot"** (matched against Vosk phrases `"row toe bot"`, `"rotor bot"`, and `"row to bot"`).
   - The robot plays `sounds/coin.wav`, enters `TRACKING` mode to turn toward you, and listens for your next utterance.
2. Speak a command:
   - **Vision behaviors:** `"track me"`, `"stop tracking"`, `"follow me"`, `"stop following"`
   - **Manual navigation:** `"drive forward"`, `"drive backward"`, `"turn left"`, `"turn right"`, `"stop driving"`
   - **Context reset:** `"clear context"` (saves conversation history to `DCIM/RTBT<timestamp>.TXT` and reloads `prompts/executive.md`)
   - **General questions / math:** Any other spoken query is routed to the configured LLM (with registered tools such as `calculator`) and spoken aloud via Piper TTS.

---

## License

This project is licensed under the **GNU General Public License v3.0**. See [LICENSE](LICENSE) for details.
