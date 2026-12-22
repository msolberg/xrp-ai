podman run --rm -it \
  --userns=keep-id:uid=1001,gid=0 \
  --device nvidia.com/gpu=all \
  --device /dev/ttyACM0 \
  --device /dev/snd \
  --device /dev/video0 \
  --device=/dev/i2c-7:/dev/i2c-7 \
  --group-add keep-groups \
  --security-opt label=disable \
  -e GEMINI_API_KEY \
  -e GEMINI_NO_THINKING \
  -e GOOGLE_API_KEY \
  -e OPENAI_API_KEY \
  -e LLM_API_KEY \
  -e LLM_BACKEND \
  -e LLM_MODEL \
  -e LLM_URL \
  -e XDG_RUNTIME_DIR=/run/user/1001 \
  -e PULSE_SERVER=unix:/run/user/1002/pulse/native \
  -v /run/user/$(id -u)/pipewire-0:/run/user/1001/pipewire-0 \
  -v /run/user/$(id -u)/pulse:/run/user/1001/pulse \
  -v ./voices:/app/voices:Z \
  -v ./sounds:/app/sounds:Z \
  -v ./models:/app/models:Z \
  -v ./vosk-cache:/app/.cache/vosk:Z \
  -v ./DCIM:/app/DCIM:Z \
  xrp-ai:latest --loglevel INFO "$@"

