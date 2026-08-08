# app.py
import os
import json
import re
import asyncio
from contextlib import asynccontextmanager
import torch
import numpy as np
import httpx
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel
from transformers import pipeline

# Global pipeline handle
nemotron_pipe = None

# ============================================================
# 1. FastAPI Lifespan (Single Model Load)
# ============================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    global nemotron_pipe

    DEVICE = 0 if torch.cuda.is_available() else -1
    TORCH_DTYPE = torch.float16 if torch.cuda.is_available() else torch.float32

    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        print("\n" + "=" * 60)
        print(f"CUDA Active! Loading Nemotron 3.5 ASR on GPU 0: [{device_name}]")
        print("=" * 60 + "\n")
    else:
        print("\n[WARNING] CUDA not detected! Running Nemotron on CPU...\n")

    nemotron_pipe = pipeline(
        "automatic-speech-recognition",
        model="nvidia/nemotron-3.5-asr-streaming-0.6b",
        trust_remote_code=True,
        dtype=TORCH_DTYPE,
        device=DEVICE
    )

    print("\n>>> SUCCESS: Nemotron 3.5 ASR Loaded and Active! <<<\n")
    
    yield
    nemotron_pipe = None


app = FastAPI(title="Nemotron 3.5 English Voice Studio", lifespan=lifespan)


# Schema for Refinement Endpoint
class RefineRequest(BaseModel):
    text: str


# ============================================================
# 2. Helpers & Inference Thread Offloading
# ============================================================
def filter_english_only(text: str) -> str:
    """Removes non-English/non-ASCII characters and cleans whitespace."""
    cleaned = re.sub(r'[^a-zA-Z0-9\s\.\,\?\!\'\"]', '', text)
    return ' '.join(cleaned.split())


def _run_nemotron_inference(audio_data):
    """Synchronous CUDA inference wrapper to offload from event loop."""
    with torch.no_grad():
        result = nemotron_pipe(
            audio_data,
            generate_kwargs={
                "target_lang": "en",
                "language": "english",
                "max_new_tokens": 128
            }
        )
        raw_text = result[0].get("text", "").strip() if isinstance(result, list) else result.get("text", "").strip()
        return filter_english_only(raw_text)


def parse_gemma_response(response_text: str):
    """Extracts thinking process tags and returns (clean_text, thought_text)."""
    thought_match = re.search(
        r'<(?:think|thought)>(.*?)</(?:think|thought)>',
        response_text,
        re.DOTALL | re.IGNORECASE
    )
    if thought_match:
        thought_text = thought_match.group(1).strip()
        clean_text = re.sub(
            r'<(?:think|thought)>.*?</(?:think|thought)>',
            '',
            response_text,
            flags=re.DOTALL | re.IGNORECASE
        ).strip()
    else:
        thought_text = ""
        clean_text = response_text.strip()

    return clean_text, thought_text


async def correct_transcript_with_gemma(raw_text: str):
    url = "http://127.0.0.1:8888/v1/messages"
    estimated_tokens = int(len(raw_text.split()) * 1.5)
    dynamic_max_tokens = max(512, min(4096, estimated_tokens + 256))

    headers = {
        "Content-Type": "application/json",
        "Authorization": "Bearer sk-unsloth-cd18f84f4e4b82af568b99fc98f3fe6a",
        "anthropic-version": "2023-06-01"
    }

    payload = {
        "model": "unsloth/gemma-4-E2B-it-qat-GGUF",
        "system": (
            "You are a professional speech transcription editor. Fix grammar, punctuation, "
            "remove spoken filler words (e.g., 'um', 'uh', 'like'), and format the text into clear, "
            "readable paragraphs. Preserve the speaker's original intent completely. "
            "If you generate internal reasoning, enclose it strictly inside <think>...</think> tags. "
            "Return the final refined text outside the tags."
        ),
        "max_tokens": dynamic_max_tokens,
        "temperature": 0.1,
        "messages": [{"role": "user", "content": raw_text}]
    }

    async with httpx.AsyncClient() as client:
        try:
            print(f" [Gemma 2] Sending refinement request ({len(raw_text)} chars)...", flush=True)
            response = await client.post(url, json=payload, headers=headers, timeout=60.0)
            response.raise_for_status()
            data = response.json()
            raw_response = data["content"][0]["text"].strip()
            return parse_gemma_response(raw_response)
        except Exception as e:
            print(f" [Gemma Refinement Warning]: {e}", flush=True)
            return raw_text, f"Refinement error: {str(e)}"


# ============================================================
# 3. HTTP Endpoints & WebSockets
# ============================================================
@app.get("/")
async def serve_index():
    if os.path.exists("index.html"):
        return FileResponse("index.html")
    return {"error": "index.html not found in working directory."}


@app.post("/api/refine")
async def api_refine(req: RefineRequest):
    """HTTP Endpoint for triggering Gemma 2 document refinement."""
    if not req.text.strip():
        return {"text": "", "thought": "No input text provided."}

    clean_text, thought_text = await correct_transcript_with_gemma(req.text)
    return {
        "text": clean_text,
        "thought": thought_text
    }


@app.websocket("/ws/dictation")
async def dictation_endpoint(websocket: WebSocket):
    await websocket.accept()
    print(" [Client Connected] Non-blocking audio stream active.", flush=True)

    audio_buffer = np.array([], dtype=np.float32)
    accumulated_history = ""
    silence_frames = 0

    MIN_SAMPLES = 8000            # 0.5s @ 16kHz
    MAX_BUFFER_SAMPLES = 48000    # 3.0s @ 16kHz
    SILENCE_THRESHOLD = 0.008     # Sensitive silence threshold
    SILENCE_COMMIT_FRAMES = 12    # ~0.6s of silence to commit phrase

    try:
        while True:
            message = await websocket.receive()

            if message.get("type") == "websocket.disconnect":
                print(" [Client Disconnected]", flush=True)
                break

            # Handle Audio PCM Bytes
            if "bytes" in message and message["bytes"]:
                chunk = np.frombuffer(message["bytes"], dtype=np.int16).astype(np.float32) / 32768.0
                if len(chunk) == 0:
                    continue

                chunk_rms = np.sqrt(np.mean(chunk ** 2))
                if chunk_rms < SILENCE_THRESHOLD:
                    silence_frames += 1
                else:
                    silence_frames = 0

                audio_buffer = np.concatenate((audio_buffer, chunk))

                should_commit = (silence_frames >= SILENCE_COMMIT_FRAMES and len(audio_buffer) >= MIN_SAMPLES) or \
                                (len(audio_buffer) >= MAX_BUFFER_SAMPLES)

                if should_commit:
                    committed_segment = await asyncio.to_thread(_run_nemotron_inference, audio_buffer)

                    if committed_segment:
                        if accumulated_history:
                            accumulated_history = f"{accumulated_history} {committed_segment}"
                        else:
                            accumulated_history = committed_segment

                        print(f" >>> [Committed Segment]: {committed_segment}", flush=True)
                        await websocket.send_json({
                            "type": "raw_update",
                            "text": accumulated_history
                        })

                    audio_buffer = np.array([], dtype=np.float32)
                    silence_frames = 0
                    continue

                if len(audio_buffer) >= MIN_SAMPLES:
                    live_segment = await asyncio.to_thread(_run_nemotron_inference, audio_buffer)

                    if live_segment:
                        full_display = f"{accumulated_history} {live_segment}".strip() if accumulated_history else live_segment
                        await websocket.send_json({
                            "type": "raw_update",
                            "text": full_display
                        })

            # Handle Control Actions
            elif "text" in message and message["text"]:
                command = json.loads(message["text"])
                action = command.get("action")

                if action == "clear":
                    accumulated_history = ""
                    audio_buffer = np.array([], dtype=np.float32)
                    silence_frames = 0
                    print(" [State Cleared]", flush=True)

    except WebSocketDisconnect:
        print(" [Client Disconnected]", flush=True)
    except Exception as e:
        print(f" [WebSocket Error]: {e}", flush=True)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)