"""
J.A.R.V.I.S. Backend — FastAPI + WebSocket + Async Voice Pipeline.
Runs the wake-word → VAD → Whisper → Ollama → Piper loop entirely offline.
"""

import asyncio
import json
import os
import sys
import time
import wave
import io
import threading
from pathlib import Path
from typing import Optional

import numpy as np
import sounddevice as sd
import webrtcvad
from faster_whisper import WhisperModel
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

async def handle_text_command(text: str) -> None:
    """Process a text command typed in the HUD (same flow as voice)."""
    broadcast_sync({"type": "transcript", "role": "user", "text": text})
    print(f"[JARVIS] User (text): {text}")

    set_state(PipelineState.PROCESSING)
    try:
        response_text = await query_ollama(text)
    except Exception as e:
        response_text = f"Error: {e}"

    broadcast_sync({"type": "transcript", "role": "assistant", "text": response_text})
    print(f"[JARVIS] Assistant: {response_text}")

    set_state(PipelineState.SPEAKING)
    try:
        wav = await asyncio.get_event_loop().run_in_executor(None, synthesize_speech, response_text)
        if wav:
            await asyncio.get_event_loop().run_in_executor(None, play_audio, wav)
    except Exception as e:
        print(f"[JARVIS] TTS error: {e}")

    set_state(PipelineState.LISTENING_WAKE)

# Add parent dir to path for tool imports
sys.path.insert(0, str(Path(__file__).parent.parent))
from backend import tools

# ── Configuration ──────────────────────────────────────────────────────────
SAMPLE_RATE = 16000
FRAME_MS = 30
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000  # 480 samples
FRAME_BYTES = FRAME_SAMPLES * 2  # 960 bytes (int16)

WAKE_WORD_MODEL = "hey_jarvis"
WAKE_THRESHOLD = 0.5
VAD_AGGRESSIVENESS = 2
SILENCE_MS = 800  # silence duration to end utterance
MIN_SPEECH_MS = 300

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
OLLAMA_MODEL = "llama3.2:3b"

PIPER_VOICE_DIR = Path(__file__).parent.parent / "models"
PIPER_VOICE_NAME = "en_US-lessac-medium"

# ── Global state ───────────────────────────────────────────────────────────
app = FastAPI(title="J.A.R.V.I.S.")

# WebSocket clients
ws_clients: set[WebSocket] = set()

# Voice pipeline state
class PipelineState:
    IDLE = "IDLE"
    LISTENING_WAKE = "LISTENING_WAKE"
    ACTIVE_LISTENING = "ACTIVE_LISTENING"
    PROCESSING = "PROCESSING"
    SPEAKING = "SPEAKING"


current_state = PipelineState.IDLE
state_lock = threading.Lock()

# Audio buffers
audio_queue: asyncio.Queue = None
loop: asyncio.AbstractEventLoop = None

# Models (loaded lazily)
whisper_model: Optional[WhisperModel] = None
oww_model = None
vad = None
piper_voice = None

# Mic stream
mic_stream: Optional[sd.InputStream] = None


# ── WebSocket broadcast ────────────────────────────────────────────────────

async def broadcast(message: dict) -> None:
    """Send a JSON message to all connected WebSocket clients."""
    dead = set()
    for ws in ws_clients:
        try:
            await ws.send_json(message)
        except Exception:
            dead.add(ws)
    ws_clients.difference_update(dead)


def broadcast_sync(message: dict) -> None:
    """Thread-safe broadcast from sync code."""
    if loop and not loop.is_closed():
        asyncio.run_coroutine_threadsafe(broadcast(message), loop)


def set_state(new_state: str) -> None:
    global current_state
    with state_lock:
        current_state = new_state
    broadcast_sync({"type": "state", "state": new_state})


# ── Model loading ──────────────────────────────────────────────────────────

def load_models() -> None:
    """Load all local models. Called once at startup."""
    global whisper_model, oww_model, vad, piper_voice

    # 1. openWakeWord
    import openwakeword
    from openwakeword.model import Model as OWWModel

    # Download models if not present
    try:
        oww_model = OWWModel(
            wakeword_models=[WAKE_WORD_MODEL],
            inference_framework="onnx",
        )
        print(f"[JARVIS] openWakeWord loaded: {WAKE_WORD_MODEL}")
    except Exception as e:
        print(f"[JARVIS] openWakeWord init failed: {e}")
        # Try downloading models first
        openwakeword.utils.download_models()
        oww_model = OWWModel(
            wakeword_models=[WAKE_WORD_MODEL],
            inference_framework="onnx",
        )

    # 2. faster-whisper (tiny.en for speed, CPU int8)
    whisper_model = WhisperModel(
        "tiny.en",
        device="cpu",
        compute_type="int8",
        download_root=str(Path(__file__).parent.parent / "models" / "whisper"),
    )
    print("[JARVIS] faster-whisper loaded (tiny.en, int8)")

    # 3. WebRTC VAD
    vad = webrtcvad.Vad(VAD_AGGRESSIVENESS)
    print(f"[JARVIS] WebRTC VAD loaded (aggressiveness={VAD_AGGRESSIVENESS})")

    # 4. Piper TTS voice check
    voice_path = PIPER_VOICE_DIR / f"{PIPER_VOICE_NAME}.onnx"
    if not voice_path.exists():
        print(f"[JARVIS] Piper voice not found at {voice_path}")
        print(f"[JARVIS] Run: python -m piper.download_voices {PIPER_VOICE_NAME}")
    else:
        print(f"[JARVIS] Piper voice found: {voice_path}")


# ── Audio capture ──────────────────────────────────────────────────────────

def audio_callback(indata: np.ndarray, frames: int, time_info, status) -> None:
    """Called by sounddevice for each audio block. Runs in audio thread."""
    if status:
        print(f"[JARVIS] Audio status: {status}")
    # Convert float32 to int16
    pcm = (indata[:, 0] * 32767).astype(np.int16).tobytes()
    if loop and audio_queue:
        asyncio.run_coroutine_threadsafe(audio_queue.put(pcm), loop)


def start_mic() -> None:
    """Start the microphone input stream."""
    global mic_stream
    mic_stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype=np.float32,
        blocksize=FRAME_SAMPLES,
        callback=audio_callback,
    )
    mic_stream.start()
    print("[JARVIS] Microphone stream started")


def stop_mic() -> None:
    global mic_stream
    if mic_stream:
        mic_stream.stop()
        mic_stream.close()
        mic_stream = None


# ── Wake word detection ────────────────────────────────────────────────────

def check_wake_word(pcm_bytes: bytes) -> bool:
    """Run openWakeWord on a 30ms frame. Returns True if wake word detected."""
    global oww_model
    if oww_model is None:
        return False
    try:
        # openWakeWord expects int16 numpy array
        audio_int16 = np.frombuffer(pcm_bytes, dtype=np.int16)
        prediction = oww_model.predict(audio_int16)
        score = prediction.get(WAKE_WORD_MODEL, 0.0)
        if score >= WAKE_THRESHOLD:
            print(f"[JARVIS] Wake word detected! (score={score:.2f})")
            return True
    except Exception as e:
        print(f"[JARVIS] Wake word error: {e}")
    return False


# ── VAD segmentation ───────────────────────────────────────────────────────

class SpeechSegmenter:
    """Collects speech frames using WebRTC VAD and emits complete utterances."""

    def __init__(self):
        self.vad = webrtcvad.Vad(VAD_AGGRESSIVENESS)
        self.speech_frames: list[bytes] = []
        self.silence_ms = 0
        self.speech_ms = 0
        self.active = False

    def reset(self):
        self.speech_frames.clear()
        self.silence_ms = 0
        self.speech_ms = 0
        self.active = False

    def add_frame(self, pcm_bytes: bytes) -> Optional[bytes]:
        """Add one 30ms frame. Returns complete utterance bytes when silence ends speech."""
        if len(pcm_bytes) != FRAME_BYTES:
            return None

        is_speech = self.vad.is_speech(pcm_bytes, SAMPLE_RATE)

        if is_speech:
            self.speech_frames.append(pcm_bytes)
            self.speech_ms += FRAME_MS
            self.silence_ms = 0
            self.active = True
        elif self.active:
            self.silence_ms += FRAME_MS
            if self.silence_ms >= SILENCE_MS:
                if self.speech_ms >= MIN_SPEECH_MS:
                    utterance = b"".join(self.speech_frames)
                    self.reset()
                    return utterance
                else:
                    self.reset()
        return None


# ── Speech-to-Text ─────────────────────────────────────────────────────────

def transcribe(pcm_bytes: bytes) -> str:
    """Transcribe PCM int16 audio using faster-whisper."""
    global whisper_model
    if whisper_model is None:
        return ""

    # Convert int16 bytes to float32 numpy array
    audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0

    # Run transcription
    segments, info = whisper_model.transcribe(
        audio,
        beam_size=1,
        best_of=1,
        language="en",
        vad_filter=False,
        condition_on_previous_text=False,
    )
    text = " ".join(seg.text.strip() for seg in segments if seg.text.strip())
    return text


# ── Ollama LLM with tool calling ───────────────────────────────────────────

async def query_ollama(user_text: str) -> str:
    """Send user text to Ollama with tools. Handle tool calls and return final response."""
    import requests

    messages = [
        {
            "role": "system",
            "content": (
                "You are J.A.R.V.I.S., a helpful, efficient local voice assistant. "
                "Keep responses concise (1-2 sentences) since they will be spoken aloud. "
                "Use the provided tools when the user asks you to perform actions. "
                "When a tool returns a result, summarize it naturally."
            ),
        },
        {"role": "user", "content": user_text},
    ]

    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "tools": tools.OLLAMA_TOOLS,
        "stream": False,
        "options": {"temperature": 0.3, "num_predict": 150},
    }

    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        msg = data.get("message", {})

        # Check for tool calls
        tool_calls = msg.get("tool_calls", [])
        if tool_calls:
            # Execute each tool call
            for tc in tool_calls:
                func_name = tc["function"]["name"]
                args = tc["function"].get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}

                print(f"[JARVIS] Tool call: {func_name}({args})")

                # Handle destructive confirmation
                if func_name == "take_screenshot" and tools.CONFIRM_DESTRUCTIVE:
                    pending = tools.get_pending_confirmation()
                    if pending and pending.get("action") == "screenshot":
                        tools.clear_pending_confirmation()
                    else:
                        tools.request_destructive_action("screenshot", "take a screenshot")
                        return "This action requires confirmation. Say 'confirm' to proceed or 'cancel' to abort."

                tool_fn = tools.TOOL_MAP.get(func_name)
                if tool_fn:
                    try:
                        result = tool_fn(**args)
                    except Exception as e:
                        result = {"success": False, "message": str(e)}
                else:
                    result = {"success": False, "message": f"Unknown tool: {func_name}"}

                # Feed result back to model
                messages.append(msg)
                messages.append({
                    "role": "tool",
                    "content": json.dumps(result),
                    "tool_name": func_name,
                })

            # Get final response after tool execution
            payload["messages"] = messages
            resp2 = requests.post(OLLAMA_URL, json=payload, timeout=60)
            resp2.raise_for_status()
            data2 = resp2.json()
            final_msg = data2.get("message", {})
            return final_msg.get("content", "Done.").strip()

        # No tool calls — direct response
        return msg.get("content", "I'm not sure how to respond to that.").strip()

    except requests.exceptions.ConnectionError:
        return "I cannot reach the local Ollama server. Please make sure Ollama is running."
    except Exception as e:
        return f"An error occurred: {str(e)}"


# ── Text-to-Speech (Piper) ─────────────────────────────────────────────────

def synthesize_speech(text: str) -> Optional[bytes]:
    """Synthesize text to WAV audio bytes using Piper."""
    try:
        import piper
        from piper import PiperVoice

        voice_path = PIPER_VOICE_DIR / f"{PIPER_VOICE_NAME}.onnx"
        config_path = PIPER_VOICE_DIR / f"{PIPER_VOICE_NAME}.onnx.json"

        if not voice_path.exists() or not config_path.exists():
            print(f"[JARVIS] Piper voice files not found in {PIPER_VOICE_DIR}")
            return None

        voice = PiperVoice.load(str(voice_path), config_path=str(config_path))

        # Synthesize to WAV in memory
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav_file:
                voice.synthesize_wav(text, wav_file)
        return buf.getvalue()

    except Exception as e:
        print(f"[JARVIS] Piper TTS error: {e}")
        return None


def play_audio(wav_bytes: bytes) -> None:
    """Play WAV audio bytes through the default speaker."""
    if not wav_bytes:
        return
    try:
        buf = io.BytesIO(wav_bytes)
        with wave.open(buf, "rb") as wav:
            frames = wav.readframes(wav.getnframes())
            sr = wav.getframerate()
            channels = wav.getnchannels()
            audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
            if channels == 2:
                audio = audio.reshape(-1, 2)
            sd.play(audio, samplerate=sr)
            sd.wait()
    except Exception as e:
        print(f"[JARVIS] Audio playback error: {e}")
        
        
   


# ── Main voice pipeline loop ───────────────────────────────────────────────

async def voice_pipeline() -> None:
    """Main async loop: wake word → VAD → STT → LLM → TTS."""
    global audio_queue

    audio_queue = asyncio.Queue()
    segmenter = SpeechSegmenter()
    wake_detected = False
    confirmation_pending = False

    set_state(PipelineState.LISTENING_WAKE)

    while True:
        try:
            pcm = await asyncio.wait_for(audio_queue.get(), timeout=0.5)
        except asyncio.TimeoutError:
            continue

        if not wake_detected:
            # Phase 1: listening for wake word
            if check_wake_word(pcm):
                wake_detected = True
                segmenter.reset()
                set_state(PipelineState.ACTIVE_LISTENING)
                broadcast_sync({"type": "transcript", "role": "system", "text": "Wake word detected. Listening..."})
            continue

        # Phase 2: active listening — collect speech via VAD
        utterance = segmenter.add_frame(pcm)
        if utterance is None:
            continue

        # Phase 3: process utterance
        set_state(PipelineState.PROCESSING)
        broadcast_sync({"type": "transcript", "role": "user", "text": "..."})

        # STT
        try:
            text = await asyncio.get_event_loop().run_in_executor(None, transcribe, utterance)
        except Exception as e:
            print(f"[JARVIS] STT error: {e}")
            text = ""

        if not text or len(text.strip()) < 2:
            set_state(PipelineState.ACTIVE_LISTENING)
            broadcast_sync({"type": "transcript", "role": "system", "text": "Didn't catch that. Still listening..."})
            continue

        broadcast_sync({"type": "transcript", "role": "user", "text": text})
        print(f"[JARVIS] User: {text}")

        # Check for confirmation responses
        lower = text.lower().strip()
        if confirmation_pending:
            if "confirm" in lower or "yes" in lower:
                confirmation_pending = False
                tools.clear_pending_confirmation()
                # Execute pending action
                result = tools.take_screenshot()
                response_text = result.get("message", "Done.")
            elif "cancel" in lower or "no" in lower:
                confirmation_pending = False
                tools.clear_pending_confirmation()
                response_text = "Cancelled."
            else:
                response_text = "Please say 'confirm' or 'cancel'."
        else:
            # Normal LLM query
            response_text = await query_ollama(text)

            # Check if tool requested confirmation
            pending = tools.get_pending_confirmation()
            if pending:
                confirmation_pending = True

        broadcast_sync({"type": "transcript", "role": "assistant", "text": response_text})
        print(f"[JARVIS] Assistant: {response_text}")

        # Phase 4: TTS
        set_state(PipelineState.SPEAKING)
        try:
            wav = await asyncio.get_event_loop().run_in_executor(None, synthesize_speech, response_text)
            if wav:
                await asyncio.get_event_loop().run_in_executor(None, play_audio, wav)
        except Exception as e:
            print(f"[JARVIS] TTS error: {e}")

        # Reset for next wake word
        wake_detected = False
        segmenter.reset()
        set_state(PipelineState.LISTENING_WAKE)
        broadcast_sync({"type": "transcript", "role": "system", "text": "Listening for wake word..."})


# ── FastAPI endpoints ──────────────────────────────────────────────────────

@app.on_event("startup")
async def startup() -> None:
    global loop
    loop = asyncio.get_event_loop()

    # Load models in background thread to avoid blocking
    await loop.run_in_executor(None, load_models)

    # Start mic
    start_mic()

    # Start voice pipeline
    asyncio.create_task(voice_pipeline())
    print("[JARVIS] Backend ready. Say 'Hey Jarvis' to wake me up.")


@app.on_event("shutdown")
async def shutdown() -> None:
    stop_mic()


@app.get("/")
async def serve_ui():
    candidates = [
        Path(__file__).parent.parent / "ui" / "index.html",
        Path.cwd() / "ui" / "index.html",
        Path(__file__).parent / "ui" / "index.html",
        Path(__file__).resolve().parent.parent.parent / "jarvis-local" / "ui" / "index.html",
    ]
    for ui_path in candidates:
        if ui_path.exists():
            return HTMLResponse(ui_path.read_text(encoding="utf-8"))
    return HTMLResponse(
        "<h1>UI not found</h1>"
        "<p>Tried:</p><ul>"
        + "".join(f"<li>{p}</li>" for p in candidates)
        + "</ul>",
        status_code=404,
    )


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    ws_clients.add(ws)
    await ws.send_json({"type": "state", "state": current_state})
    try:
        while True:
            raw = await ws.receive_text()
            if raw == "ping":
                await ws.send_json({"type": "pong"})
                continue
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if msg.get("type") == "chat":
                text = (msg.get("text") or "").strip()
                if not text:
                    continue
                # Process as if it came from the voice pipeline
                asyncio.create_task(handle_text_command(text))
    except WebSocketDisconnect:
        pass
    finally:
        ws_clients.discard(ws)


# ── Telemetry broadcaster ──────────────────────────────────────────────────

async def telemetry_loop() -> None:
    """Push system telemetry to UI every 2 seconds."""
    while True:
        try:
            stats = tools.get_system_stats()
            await broadcast({"type": "telemetry", "data": stats})
        except Exception as e:
            print(f"[JARVIS] Telemetry error: {e}")
        await asyncio.sleep(2)


@app.on_event("startup")
async def start_telemetry() -> None:
    asyncio.create_task(telemetry_loop())


# ── Entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")