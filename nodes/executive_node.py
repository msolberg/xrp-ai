import time
import queue
import threading
import logging
import json
import os
import urllib.error
import urllib.request
from typing import Optional
import sounddevice as sd
import wave
import numpy as np

from piper import PiperVoice

voice = PiperVoice.load("voices/en_US-lessac-medium.onnx")

from state.eventloop import RotobotEvent
from state.worldstate import WorldState
from tools import TOOLS, ToolContext, execute_tool

logger = logging.getLogger(__name__)

DEFAULT_LOCAL_LLM_URL = "http://host.containers.internal:8080/v1/chat/completions"
DEFAULT_OPENAI_LLM_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_GEMINI_LLM_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
DEFAULT_LOCAL_LLM_MODEL = "local"
DEFAULT_OPENAI_LLM_MODEL = "gpt-4o-mini"
DEFAULT_GEMINI_LLM_MODEL = "gemini-flash-latest"

_BACKEND_DEFAULTS = {
    "local": {
        "url": DEFAULT_LOCAL_LLM_URL,
        "model": DEFAULT_LOCAL_LLM_MODEL,
        "env_vars": ("LLM_API_KEY",),
        "key_required": False,
    },
    "openai": {
        "url": DEFAULT_OPENAI_LLM_URL,
        "model": DEFAULT_OPENAI_LLM_MODEL,
        "env_vars": ("LLM_API_KEY", "OPENAI_API_KEY"),
        "key_required": True,
    },
    "gemini": {
        "url": DEFAULT_GEMINI_LLM_URL,
        "model": DEFAULT_GEMINI_LLM_MODEL,
        "env_vars": ("LLM_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"),
        "key_required": True,
    },
}


class Executive(threading.Thread):
    def __init__(
        self,
        event_queue: queue.Queue,
        worldstate,
        nav,
        playback_device=4,
        llm_url: Optional[str] = None,
        llm_backend: str = "local",
        llm_model: Optional[str] = None,
        gemini_api_key: Optional[str] = None,
        llm_api_key: Optional[str] = None,
        gemini_thinking: bool = True,
        lights=None,
    ):
        super().__init__(daemon=True)
        self.event_queue = event_queue
        self.playback_device = playback_device
        self.playback = True
        self.prompt_file = "prompts/executive.md"
        self.llm_temperature = 0.2
        self.reply_temperature = 0.7
        self.context = []
        self.worldstate = worldstate
        self.nav = nav
        self.lights = lights
        self.rec_dir = "DCIM"
        self.speaking = False
        self.running = True
        self.configure_llm(
            llm_backend=llm_backend,
            llm_url=llm_url,
            llm_model=llm_model,
            gemini_api_key=gemini_api_key,
            llm_api_key=llm_api_key,
            gemini_thinking=gemini_thinking,
        )
        logger.info(
            "Initializing Executive with %s LLM (%s at %s).",
            self.llm_backend,
            self.llm_model,
            self.llm_url,
        )

    @staticmethod
    def _resolve_api_key(*candidates: Optional[str]) -> Optional[str]:
        for candidate in candidates:
            if candidate:
                cleaned = candidate.strip().strip("\"'").strip()
                if cleaned:
                    return cleaned
        return None

    def configure_llm(
        self,
        llm_backend: str = "local",
        llm_url: Optional[str] = None,
        llm_model: Optional[str] = None,
        gemini_api_key: Optional[str] = None,
        llm_api_key: Optional[str] = None,
        gemini_thinking: bool = True,
    ):
        """Configure the LLM backend ('local', 'openai', or 'gemini')."""
        backend = (llm_backend or "local").lower()
        defaults = _BACKEND_DEFAULTS.get(backend)
        if defaults is None:
            supported = ", ".join(repr(k) for k in _BACKEND_DEFAULTS)
            raise ValueError(
                f"Unsupported LLM backend: {llm_backend!r}. Expected one of: {supported}."
            )

        env_candidates = [os.environ.get(var) for var in defaults["env_vars"]]
        explicit_candidates = (
            [llm_api_key, gemini_api_key] if backend == "gemini" else [llm_api_key]
        )
        api_key = self._resolve_api_key(*explicit_candidates, *env_candidates)
        if defaults["key_required"] and not api_key:
            env_hint = ", ".join(defaults["env_vars"])
            raise ValueError(
                f"{backend} backend requires an API key via llm_api_key or {env_hint}."
            )

        self.llm_backend = backend
        self.llm_api_key = api_key
        self.llm_model = llm_model or defaults["model"]
        self.gemini_thinking = bool(gemini_thinking)
        url = llm_url or defaults["url"]
        self.llm_url = url.format(model=self.llm_model) if "{model}" in url else url
    
    def save_training_data(self):
        """Append the current conversation context to training_data.jsonl for LoRA training."""
        if any(m.get("role") == "user" for m in self.context) and any(
            m.get("role") == "assistant" for m in self.context
        ):
            try:
                filename = os.path.join(self.rec_dir, "training_data.jsonl")
                record = {
                    "messages": self.context,
                    "tools": TOOLS,
                    "backend": self.llm_backend,
                    "model": self.llm_model,
                    "timestamp": int(time.time()),
                }
                with open(filename, "a", encoding="utf-8") as file:
                    file.write(json.dumps(record, ensure_ascii=False) + "\n")
            except Exception as e:
                logger.info(f"Unable to save training data - {e}")

    def clear_context(self):
        # Save the context if there's anything in there
        if len(self.context) > 0:
            try:
                filename = "DCIM/" + "RTBT" + str(int(time.time())) + ".TXT"
                with open(filename, "w", encoding="utf-8") as file:
                    json.dump(self.context, file, indent=4)
            except Exception as e:
                logger.info(f"Unable to save context - {e}")
        self.save_training_data()
        # Read the prompt from the a file
        prompt = "You are a helpful robot."
        try:
            with open(self.prompt_file, 'r', encoding='utf-8') as file:
                prompt = file.read()
        except Exception as e:
            logger.info(f"Unable to read system prompt {self.prompt_file}, {e}")
        # Reset the context
        self.context = [
            {
                "role": "system",
                "content": prompt
            }
        ]
        logger.debug(f"Cleared context")
    
    def handle_event(self, event):
        logger.info(f"Received event {event.event_type}")
        if event.event_type == "PROGRAM_START":
            self.play_wav('sounds/coin.wav')
        if event.event_type == "WAKE_WORD":
            self.nav.set_target_linear_velocity(0.0)
            self.worldstate.update_behavior("TRACKING")
            self.play_wav('sounds/coin.wav')
        if event.event_type == "OBSTACLE_DETECTED":
            resp = self.send_to_llm(f"Obstacle detected at {event.payload['distance_cm']}")
        if event.event_type == "OBJECT_APPEARED":
            resp = self.send_to_llm(f"{event.payload['label']} appeared at {event.payload['first_seen']}")
        if event.event_type == "VOICE_COMMAND":
            self.worldstate.update_behavior("IDLE")
            if 'hello' in event.payload['text']:
                self.speak("Hello!")
            elif 'nine plus ten' in event.payload['text']:
                self.speak("Twenty one!")
            elif 'capital of france' in event.payload['text']:
                self.speak("Oh wee wee wee, it is pair eee!")
            elif 'follow me' in event.payload['text']:
                self.worldstate.update_behavior("FOLLOWING")
                self.play_wav('sounds/coin.wav')
            elif 'stop following' in event.payload['text']:
                self.worldstate.update_behavior("IDLE")
                self.play_wav('sounds/coin.wav')
            elif 'track me' in event.payload['text']:
                self.worldstate.update_behavior("TRACKING")
                self.play_wav('sounds/coin.wav')
            elif 'stop tracking' in event.payload['text']:
                self.worldstate.update_behavior("IDLE")
                self.play_wav('sounds/coin.wav')
            elif 'drive forward' in event.payload['text'] or 'dr forward' in event.payload['text']:
                _, _, _, _, orientation = self.worldstate.get_snapshot()
                self.nav.set_target_heading(orientation.heading)
                self.nav.set_target_angular_velocity(0.0)
                self.nav.set_target_linear_velocity(30.0)
                self.worldstate.update_behavior("DRIVING")
                self.play_wav('sounds/coin.wav')
            elif 'drive backward' in event.payload['text'] or 'dr backward' in event.payload['text']:
                _, _, _, _, orientation = self.worldstate.get_snapshot()
                self.nav.set_target_heading(orientation.heading)
                self.nav.set_target_angular_velocity(0.0)
                self.nav.set_target_linear_velocity(-30.0)
                self.worldstate.update_behavior("DRIVING")
                self.play_wav('sounds/coin.wav')
            elif 'turn left' in event.payload['text']:
                _, _, _, _, orientation = self.worldstate.get_snapshot()
                self.nav.set_target_heading(orientation.heading + 90)
                tree = self.nav.create_tree("TURNING")
                self.nav.set_tree(tree)
                self.play_wav('sounds/coin.wav')
            elif 'turn right' in event.payload['text']:
                _, _, _, _, orientation = self.worldstate.get_snapshot()
                self.nav.set_target_heading(orientation.heading - 90)
                tree = self.nav.create_tree("TURNING")
                self.nav.set_tree(tree)
                self.play_wav('sounds/coin.wav')
            elif 'stop driving' in event.payload['text']:
                self.worldstate.update_behavior("IDLE")
                self.play_wav('sounds/coin.wav')
            elif (
                self.lights is not None
                and event.payload['text'].strip().lower()
                in ("lights on", "turn on the lights", "turn the lights on")
            ):
                self.lights.turn_on()
                self.play_wav('sounds/coin.wav')
            elif (
                self.lights is not None
                and event.payload['text'].strip().lower()
                in ("lights off", "turn off the lights", "turn the lights off")
            ):
                self.lights.turn_off()
                self.play_wav('sounds/coin.wav')
            elif 'clear context' in event.payload['text']:
                self.clear_context()
                self.speak("Cleared context")
            else:
                resp = self.send_to_llm(event.payload['text'])
                self.speak(resp)
        try:
            self.drain_event_queue()
        except Exception as e:
            logger.info(f"Error while clearing queue: {e}")
    
    def drain_event_queue(self):
        """ If events arrived while we were handling the last event, drain them together and then drop the resulting concatenated event back on the queue. """
        busy_queue = []
        obstacle = None
        detection = None
        texts = []
        
        while True:
            try:
                e = self.event_queue.get_nowait()
                busy_queue.append(e)
            except queue.Empty:
                break

        # TODO - grossly simplifying here. Need to handle these events better
        # in the future
        for e in busy_queue:
            if "OBSTACLE" in e.event_type:
                # Just keep the last obstacle, cleared or not
                obstacle = e
            if "OBJECT" in e.event_type:
                # Same with object detection
                detection = e
            if e.event_type == "VOICE_COMMAND":
                # Concatenate all the voice commands together
                cmd = (e.payload.get("text") or "").strip()
                if cmd:
                    texts.append(cmd)

        # OK. If we have text, let's emit one new voice command
        if texts:
            new_e = RotobotEvent("VOICE_COMMAND", {"text": "; ".join(texts)})
            logger.info(f"Sending up dampened voice event {new_e}")
            self.event_queue.put(new_e)
        elif obstacle:
            new_e = obstacle
            logger.info(f"Sending up dampened obstacle event {new_e}")
            self.event_queue.put(new_e)
        elif detection:
            new_e = detection
            logger.info(f"Sending up dampened detection event {new_e}")
            self.event_queue.put(new_e)
        return True

    def play_wav(self, filename):
        """Plays a wav file"""
        if not self.playback:
            logger.info(f"<{filename}>")
            return
        with wave.open(filename, "rb") as wf:
            sample_rate = wf.getframerate()
            channels = wf.getnchannels()
            frames = wf.readframes(wf.getnframes())
            
            # Convert raw PCM bytes to int16 numpy array and reshape for channels
            audio = np.frombuffer(frames, dtype=np.int16)
            try:
                if channels > 1:
                    audio = audio.reshape(-1, channels)
                    sd.play(audio, samplerate=sample_rate, device=self.playback_device)
                    sd.wait()
            except Exception as e:
                logger.info(f"[Playback Error]: {e}")
            
    def _is_native_gemini(self) -> bool:
        return (
            self.llm_backend == "gemini"
            and not self.llm_url.rstrip("/").endswith("/chat/completions")
        )

    @staticmethod
    def _gemini_no_thinking_config(model_name: Optional[str]) -> dict:
        """Build a Gemini thinkingConfig that disables/minimizes reasoning."""
        model = (model_name or "").strip().lower()
        if model.startswith(("gemini-3", "gemini-4")):
            level = "LOW" if "pro" in model else "MINIMAL"
            return {"thinkingLevel": level}
        return {"thinkingBudget": 0}

    @staticmethod
    def _to_gemini_payload(payload: dict, gemini_thinking: bool = True) -> dict:
        """Convert OpenAI-style chat completion payload to Gemini generateContent JSON."""
        system_parts = []
        contents = []
        tool_names_by_id = {}
        pending_tool_parts = []

        def flush_tool_parts():
            if pending_tool_parts:
                contents.append({"role": "user", "parts": list(pending_tool_parts)})
                pending_tool_parts.clear()

        for msg in payload.get("messages", []):
            role = msg.get("role")
            if role == "system":
                if msg.get("content"):
                    system_parts.append({"text": msg["content"]})
                continue

            if role == "tool":
                tc_id = msg.get("tool_call_id")
                tool_name = msg.get("name") or tool_names_by_id.get(tc_id) or "unknown_tool"
                raw_content = msg.get("content")
                try:
                    parsed = json.loads(raw_content) if isinstance(raw_content, str) else raw_content
                except (TypeError, ValueError):
                    parsed = raw_content
                response_obj = parsed if isinstance(parsed, dict) else {"result": parsed}
                pending_tool_parts.append(
                    {
                        "functionResponse": {
                            "name": tool_name,
                            "response": response_obj,
                        }
                    }
                )
                continue

            flush_tool_parts()
            if role == "user":
                contents.append({"role": "user", "parts": [{"text": msg.get("content") or ""}]})
            elif role == "assistant":
                parts = []
                if msg.get("content"):
                    parts.append({"text": msg["content"]})
                for tc in msg.get("tool_calls") or []:
                    fn = tc["function"]
                    raw_args = fn.get("arguments")
                    args = (
                        raw_args
                        if isinstance(raw_args, dict)
                        else (json.loads(raw_args) if raw_args else {})
                    )
                    if tc.get("id"):
                        tool_names_by_id[tc["id"]] = fn["name"]
                    part = {"functionCall": {"name": fn["name"], "args": args}}
                    sig = (tc.get("extra_content") or {}).get("google", {}).get("thought_signature")
                    if sig:
                        part["thoughtSignature"] = sig
                    parts.append(part)
                if parts:
                    contents.append({"role": "model", "parts": parts})

        flush_tool_parts()

        gemini_payload = {"contents": contents}
        if system_parts:
            gemini_payload["systemInstruction"] = {"parts": system_parts}
        generation_config = {}
        if "temperature" in payload:
            generation_config["temperature"] = payload["temperature"]
        if not gemini_thinking:
            generation_config["thinkingConfig"] = Executive._gemini_no_thinking_config(
                payload.get("model")
            )
        if generation_config:
            gemini_payload["generationConfig"] = generation_config
        if payload.get("tools"):
            gemini_payload["tools"] = [
                {"functionDeclarations": [t["function"] for t in payload["tools"]]}
            ]
        if payload.get("tool_choice") == "auto":
            gemini_payload["toolConfig"] = {"functionCallingConfig": {"mode": "AUTO"}}
        return gemini_payload

    @staticmethod
    def _from_gemini_response(data: dict) -> dict:
        """Convert Gemini generateContent JSON into OpenAI-style chat completion dict."""
        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError(f"Gemini returned no candidates: {json.dumps(data)}")

        parts = (candidates[0].get("content") or {}).get("parts") or []
        text_chunks = []
        tool_calls = []
        for idx, part in enumerate(parts):
            if "functionCall" in part:
                fc = part["functionCall"]
                tc = {
                    "id": fc.get("id") or f"call_{idx}",
                    "type": "function",
                    "function": {
                        "name": fc["name"],
                        "arguments": json.dumps(fc.get("args") or {}),
                    },
                }
                if "thoughtSignature" in part:
                    tc["extra_content"] = {
                        "google": {"thought_signature": part["thoughtSignature"]}
                    }
                tool_calls.append(tc)
            elif "text" in part and not part.get("thought"):
                text_chunks.append(part["text"])

        message = {
            "role": "assistant",
            "content": "\n".join(text_chunks) if text_chunks else None,
        }
        if tool_calls:
            message["tool_calls"] = tool_calls
        return {"choices": [{"message": message}]}

    def post_chat_completion(self, payload: dict, timeout: float = 30.0) -> dict:
        use_native_gemini = self._is_native_gemini()
        wire_payload = (
            self._to_gemini_payload(payload, gemini_thinking=self.gemini_thinking)
            if use_native_gemini
            else payload
        )
        body = json.dumps(wire_payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.llm_api_key:
            # Gemini API keys (AIza... and AQ...) work reliably via x-goog-api-key;
            # Bearer is reserved for OAuth2 access tokens (ya29...) so AQ keys aren't misparsed.
            if self.llm_backend == "gemini" and not self.llm_api_key.startswith("ya29."):
                headers["x-goog-api-key"] = self.llm_api_key
            else:
                headers["Authorization"] = f"Bearer {self.llm_api_key}"
        req = urllib.request.Request(
            self.llm_url,
            data=body,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_resp = json.loads(resp.read().decode("utf-8"))
                return (
                    self._from_gemini_response(raw_resp)
                    if use_native_gemini
                    else raw_resp
                )
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {e.code} from {self.llm_backend} LLM: {detail}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"Connection failed to {self.llm_url}: {e.reason}") from e

    def send_to_llm(self, text: str) -> Optional[str]:
        """Sends text to the configured chat completions endpoint and extracts 'content'."""
        # Append user turn
        self.context.append({"role": "user", "content": text})

        # Turn 1: model decides whether to call a tool
        first = self.post_chat_completion(
            {
                "model": self.llm_model,
                "temperature": self.llm_temperature,
                "messages": self.context,
                "tools": TOOLS,
                "tool_choice": "auto",
            }
        )
        msg = first["choices"][0]["message"]
        tool_calls = msg.get("tool_calls") or []

        if not tool_calls:
            reply = msg.get("content") or None
            self.context.append(
                {
                    "role": "assistant",
                    "content": reply,
                }
            )
            return reply

        # Append assistant message with tool_calls (preserve provider extensions like Gemini thought_signature)
        assistant_msg = {
            "role": "assistant",
            "content": msg.get("content") or "",
            "tool_calls": tool_calls,
        }
        if "extra_content" in msg:
            assistant_msg["extra_content"] = msg["extra_content"]
        self.context.append(assistant_msg)

        # Execute requested tools and append role="tool" responses
        ctx = ToolContext(worldstate=self.worldstate, nav=self.nav, lights=self.lights)
        for idx, tc in enumerate(tool_calls):
            fn = tc["function"]
            tool_name = fn["name"]
            tool_args = fn.get("arguments")
            tool_output = execute_tool(tool_name, tool_args, ctx)
            logger.info("Executed tool %s(%s) -> %s", tool_name, tool_args, tool_output)
            self.context.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.get("id") or f"call_{idx}",
                    "content": tool_output,
                }
            )

        # Turn 2: model synthesizes the final answer from tool output
        second = self.post_chat_completion(
            {
                "model": self.llm_model,
                "temperature": self.reply_temperature,
                "messages": self.context,
                "tools": TOOLS,
            }
        )
        reply = second["choices"][0]["message"].get("content") or None
        self.context.append(
            {
                "role": "assistant",
                "content": reply,
            }
        )
        return reply
        
    def speak(self, text):
        if not text or not text.strip():
            return

        self.speaking = True
        cleaned_text = text.strip()
        if "\n\n" in cleaned_text:
            cleaned_text = cleaned_text.split("\n\n")[-1].strip()
        cleaned_text = cleaned_text.strip('"\'')

        if not self.playback:
            logger.info(f"<{cleaned_text}>")
            return
        
        audio_arrays = []
        sample_rate = voice.config.sample_rate

        for chunk in voice.synthesize(cleaned_text):
            if chunk.audio_int16_array is not None:
                audio_arrays.append(chunk.audio_int16_array)
                sample_rate = chunk.sample_rate

        if not audio_arrays:
            logger.info("[TTS Error] Piper produced no audio arrays.")
            return

        # Concatenate chunk arrays into one continuous buffer
        audio_data = np.concatenate(audio_arrays)

        try:
            sd.play(audio_data, samplerate=sample_rate, device=self.playback_device)
            sd.wait()
            self.speaking = False
        except Exception as e:
            logger.info(f"[Playback Error]: {e}")
            self.speaking = False

    def stop(self):
        self.clear_context()
        self.running = False

    def run(self):
        self.clear_context()
        # Let's see if we have an output device which can take playback:
        devices = sd.query_devices()
        if devices[self.playback_device]['max_output_channels'] == 0:
            logger.info(f"Playback device {self.playback_device} has no output channels")
            self.playback = False
        
        while self.running:
            try:
                event = self.event_queue.get()
            except queue.Empty:
                continue
            
            try:
                self.handle_event(event)
            except Exception as e:
                logger.error(f"Error processing event {event.event_type} {e}")
            finally:
                self.event_queue.task_done()
