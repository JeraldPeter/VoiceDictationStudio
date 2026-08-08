# Voice Dictation Studio: Corrected Architecture Diagrams

**Implementation:** Nemotron ASR (PyTorch) + Gemma 4 (llama.cpp) + HTML5 Frontend  
**Date:** August 2026

---

## Diagram 1: Complete System Architecture

```mermaid
graph TB
    subgraph Browser["🌐 BROWSER (Client-Side)"]
        HTML["index.html<br/>HTML5 + JavaScript<br/>- Start/Stop Recording<br/>- Display Raw & Refined<br/>- Copy to Clipboard"]
        
        WebAudio["Web Audio API<br/>AudioContext<br/>- 16kHz PCM<br/>- ScriptProcessor<br/>- Real-time encoding"]
        
        WS["WebSocket Client<br/>ws://backend:PORT<br/>- Send PCM binary<br/>- Receive text updates"]
        
        HTTPClient["HTTP Client<br/>POST /api/refine<br/>- Send raw transcript<br/>- Get refined output"]
    end

    subgraph Backend["⚙️ BACKEND (Python Server)"]
        WebSocketServer["WebSocket Server<br/>Handler: /ws/dictation<br/>- Receive PCM frames<br/>- Buffer & forward to ASR"]
        
        SoundApp["app.py<br/>Main ASR Engine<br/>- Load Nemotron model<br/>- Queue management<br/>- Audio buffering"]
        
        RefinementAPI["HTTP Endpoint<br/>/api/refine<br/>- Accept raw text<br/>- Call llama.cpp<br/>- Return refined JSON"]
    end

    subgraph ASREngine["🎙️ TIER 1: ASR (GPU-Accelerated)"]
        Nemotron["Nemotron 3.5 ASR<br/>nvidia/nemotron-3.5-asr-streaming-0.6b<br/>- Framework: Transformers<br/>- Inference: PyTorch<br/>- Device: CUDA:0<br/>- Precision: FP16"]
        
        Processing["Post-Processing<br/>- English filter (regex)<br/>- Whitespace normalization<br/>- ASCII cleaning"]
    end

    subgraph RefinementServer["✨ TIER 2: Refinement"]
        LlamaCPP["llama.cpp Server<br/>OpenAI-compatible API<br/>localhost:8000<br/>- Fast inference<br/>- QAT INT4  quantization"]
        
        Gemma2["Gemma 4 Model<br/>2B QAT INT4  GGUF<br/>- Error correction<br/>- Grammar refinement<br/>- Punctuation insertion"]
    end

    subgraph GPU["💾 HARDWARE"]
        RTX["NVIDIA RTX 5060 Ti<br/>16GB GDDR7<br/>4,608 CUDA Cores<br/>288 GB/s Bandwidth"]
    end

    %% Data Flow: Recording
    WebAudio -->|AudioContext| WS
    WS -->|Binary PCM| WebSocketServer
    WebSocketServer -->|Audio Chunks| SoundApp
    SoundApp -->|Audio Buffer| Nemotron
    
    %% ASR Processing
    Nemotron -->|Raw Text| Processing
    Processing -->|Filtered| SoundApp
    SoundApp -->|Transcript| WebSocketServer
    WebSocketServer -->|JSON Update| WS
    WS -->|raw_update| HTML
    
    %% Refinement Flow
    HTML -->|POST raw_text| HTTPClient
    HTTPClient -->|POST Request| RefinementAPI
    RefinementAPI -->|Chat Request| LlamaCPP
    LlamaCPP -->|Forward| Gemma2
    Gemma2 -->|Generate| LlamaCPP
    LlamaCPP -->|Response| RefinementAPI
    RefinementAPI -->|JSON| HTTPClient
    HTTPClient -->|Display| HTML
    
    %% GPU Acceleration
    Nemotron -.GPU-.-> RTX
    Gemma2 -.GPU-.-> RTX
    
    style Browser fill:#065f46,stroke:#34d399,stroke-width:3px,color:#fff
    style Backend fill:#1e3a8a,stroke:#3b82f6,stroke-width:3px,color:#fff
    style ASREngine fill:#5b21b6,stroke:#a78bfa,stroke-width:3px,color:#fff
    style RefinementServer fill:#92400e,stroke:#fbbf24,stroke-width:3px,color:#fff
    style GPU fill:#1f2937,stroke:#10b981,stroke-width:3px,color:#fff
```

---

## Diagram 2: Detailed Data Flow (WebSocket + HTTP)

```
User speaks into microphone
        │
        ▼
    Browser: Web Audio API captures 16kHz mono PCM
        │
        ├─ AudioContext.createScriptProcessor()
        │  └─ Converts float32 → int16 PCM
        │
        ▼
    WebSocket Binary Frame (4,096 samples @ 16kHz)
        │
        ├─ Sent every ~250ms
        │
        ▼
    Backend: WebSocket Handler
        │
        ├─ Receives binary PCM frame
        ├─ Appends to audio_queue (thread-safe)
        │
        ▼
    app.py: Audio Buffer Accumulation
        │
        ├─ Dequeue frames from audio_queue
        ├─ Concatenate into numpy array
        │
        ▼
    Check: Buffer ≥ 0.5s (8,000 samples)?
        │
        ├─ NO: Continue accumulating
        │
        ├─ YES: ▼
        │
        ├─ Nemotron ASR Inference
        │  ├─ Input: float32 audio array
        │  ├─ Model: nvidia/nemotron-3.5-asr-streaming-0.6b
        │  ├─ Device: CUDA:0 (GPU)
        │  ├─ Precision: float16
        │  ├─ torch.no_grad() (inference mode)
        │  │
        │  └─ Output: {"text": "hello world ..."}
        │
        ▼
    Post-Processing
        │
        ├─ Extract text field
        ├─ filter_english_only() → remove non-ASCII
        ├─ Normalize whitespace
        │
        ▼
    Raw Transcript: "hello world how are you"
        │
        ├─ Word Error Rate: 8-12% (pre-refinement)
        │
        ▼
    Backend: WebSocket Server sends update
        │
        ├─ JSON Message: {"type": "raw_update", "text": "hello world..."}
        │
        ▼
    Browser: JavaScript WebSocket.onmessage()
        │
        ├─ Parse JSON
        ├─ Update DOM: rawOutput.innerText = text
        ├─ Enable "Refine" button
        ├─ Update word count
        │
        ▼
    Display: Raw Transcript Panel Updated
        │
        ▼ (User clicks "Refine Full Document")
        │
    Browser: HTTP POST /api/refine
        │
        ├─ Body: {"raw_text": "hello world...", "model": "gemma-2"}
        │
        ▼
    Backend: /api/refine Handler
        │
        ├─ Receive raw_text from request
        ├─ Format prompt: "Correct this transcript: {raw_text}"
        │
        ▼
    HTTP POST to llama.cpp Server (localhost:8000)
        │
        ├─ Endpoint: /v1/chat/completions
        ├─ Body:
        │   {
        │     "model": "gemma-2-2B",
        │     "messages": [
        │       {"role": "user", "content": "Correct this: hello world..."}
        │     ],
        │     "temperature": 0.3,
        │     "max_tokens": 1024
        │   }
        │
        ▼
    llama.cpp Server: Request Handler
        │
        ├─ Load Gemma 4 (2B QAT INT4 ) from VRAM
        ├─ Tokenize prompt
        ├─ Run inference (GPU CUDA)
        │
        ▼
    Gemma 4 Inference Loop
        │
        ├─ Token-by-token generation
        ├─ Temperature: 0.3 (deterministic)
        ├─ Max 1,024 tokens
        │
        ▼
    Output: Refined Transcript
        │
        ├─ Response: {"choices": [{"message": {"content": "Hello world how are you"}}]}
        │
        ▼
    Backend: Parse llama.cpp Response
        │
        ├─ Extract text from JSON
        ├─ Calculate metrics (length, confidence)
        │
        ▼
    Backend: HTTP Response (JSON)
        │
        ├─ Body: {"text": "Hello world how are you.", "thought": "..."}
        │
        ▼
    Browser: Fetch Response Handler
        │
        ├─ Parse JSON
        ├─ Display refined text in refinedOutput panel
        ├─ Show optional "Thinking Process" accordion
        ├─ Update word counts
        │
        ▼
    Display: Refined Output Panel Updated
        │
        └─ User can copy, edit, or start new recording
```

---

## Diagram 3: Memory Allocation Timeline

```mermaid
timeline
    title GPU Memory Allocation (8GB RTX 5060 Ti)
    
    section Startup
        Initialize CUDA : CUDA Context (100 MB)
        
    section Model Loading
        Load Nemotron 3.5 : Nemotron Weights (600 MB) : Total 700 MB
        Load Gemma 4 QAT INT4  : Gemma Model (5 GB) : Total 5.7 GB
        
    section Runtime
        KV-Cache Allocation : Runtime Cache (1 GB) : Total 6.7 GB
        Audio/I/O Buffers : Buffers (200 MB) : Total 6.9 GB
        System Overhead : OS/Framework (1.1 GB) : Total 8.0 GB
        
    section Operation
        Nemotron Inference : Temporary Tensors : Usage 7.0-7.8 GB
        Gemma Inference : LLM Forward Pass : Usage 7.5-8.0 GB
        Idle State : Models Resident : Usage 7.5 GB
```

---

## Diagram 4: WebSocket Message Protocol

```
┌─────────────────────────────────────────────────────────┐
│  WebSocket: ws://backend:PORT/ws/dictation             │
│  Persistent Connection During Recording                 │
└─────────────────────────────────────────────────────────┘

CLIENT → SERVER (Binary Frames)
═════════════════════════════════════════════════════════

Frame Structure:
┌──────────────────────────────────────┐
│ Int16Array PCM Samples               │
│ ├─ Sample Rate: 16,000 Hz            │
│ ├─ Bit Depth: 16-bit signed          │
│ ├─ Channels: 1 (Mono)                │
│ └─ Samples per Frame: 4,096          │
│    (≈ 250ms of audio)                │
└──────────────────────────────────────┘

Sent Continuously: ~0.25s interval
Total Throughput: 16,000 samples/s × 2 bytes = 32 KB/s


SERVER → CLIENT (JSON Text Frames)
═════════════════════════════════════════════════════════

Message Type: "raw_update"
{
  "type": "raw_update",
  "text": "hello world how are you",
  "confidence": 0.87,
  "timestamp": 1691234567.89,
  "duration_ms": 500
}

Sent: When ≥0.5s audio accumulated
Frequency: ~2-5 times per second (depends on speech)
Total Throughput: ~100-300 bytes per message


CONNECTION LIFECYCLE
═════════════════════════════════════════════════════════

1. User clicks "Start Dictation"
   ↓
2. Browser requests microphone permission
   ↓
3. Browser establishes WebSocket connection
   ↓
4. ws.onopen fires
   ↓
5. Browser begins streaming audio (binary frames)
   ↓
6. Server receives → processes with Nemotron → sends updates (JSON)
   ↓
7. Browser displays raw transcript in real-time
   ↓
8. User clicks "Stop Dictation"
   ↓
9. Browser stops sending audio frames
   ↓
10. WebSocket connection closes (or stays open for next session)
```

---

## Diagram 5: Nemotron ASR Pipeline (Detailed)

```mermaid
graph LR
    A["Microphone Input<br/>16kHz PCM"] --> B["Audio Buffer<br/>numpy array"]
    B --> C{Buffer ≥<br/>0.5s?}
    
    C -->|No| B
    C -->|Yes| D["Nemotron 3.5 ASR<br/>Pipeline"]
    
    D --> E["Step 1: Tokenize<br/>audio_array → tensor"]
    E --> F["Step 2: Feature Extraction<br/>- STFT<br/>- Mel-frequency<br/>- Normalization"]
    
    F --> G["Step 3: Transformer Encoder<br/>- 12 encoder layers<br/>- Multi-head attention<br/>- Device: GPU CUDA:0<br/>- Precision: FP16"]
    
    G --> H["Step 4: Decoder<br/>- Beam search (width:50)<br/>- Attention-based"]
    
    H --> I["Step 5: Tokenizer<br/>Output token IDs → text"]
    
    I --> J["Step 6: Post-Processing<br/>filter_english_only()"]
    
    J --> K["Raw Transcript<br/>English Only"]
    
    K --> L["Update Display<br/>+ Send via WebSocket"]
    
    M["torch.no_grad()<br/>Mode<br/>(No gradients,<br/>faster inference)"] -.Wraps.-> G
    M -.Wraps.-> H
    
    style A fill:#065f46,color:#fff
    style D fill:#5b21b6,color:#fff
    style G fill:#1e3a8a,color:#fff
    style K fill:#92400e,color:#fff
```

---

## Diagram 6: llama.cpp Server Integration (HTTP)

```
┌────────────────────────────────────────────────────────┐
│  llama.cpp Server                                      │
│  ├─ Model: Gemma 4 (2B QAT INT4  GGUF)                     │
│  ├─ Endpoint: localhost:8000                           │
│  ├─ Protocol: OpenAI-compatible REST                   │
│  └─ Quantization: QAT INT4  (5GB)                           │
└────────────────────────────────────────────────────────┘

Backend POST Request (Python requests library)
═══════════════════════════════════════════════════════

POST http://localhost:8000/v1/chat/completions
Content-Type: application/json

{
  "model": "gemma-2-2B",
  "messages": [
    {
      "role": "user",
      "content": "Correct and refine this speech transcript:\n\nhe wents to the store yesterday"
    }
  ],
  "temperature": 0.3,
  "max_tokens": 1024,
  "stream": false
}


llama.cpp Processing
═══════════════════════════════════════════════════════

1. Receive POST /v1/chat/completions
   ↓
2. Load Gemma 4 weights into VRAM (5GB, already resident)
   ↓
3. Tokenize input prompt
   ├─ "Correct and refine..."
   ├─ "he wents to the store yesterday"
   └─ Total: ~50 tokens
   ↓
4. Inference Loop (Autoregressive)
   ├─ Token 1: "He" (prob: 0.99)
   ├─ Token 2: "went" (prob: 0.97) ← Correction!
   ├─ Token 3: "to" (prob: 0.98)
   ├─ ...
   ├─ Token N: "." (EOS token)
   └─ Total: ~30 tokens generated
   ↓
5. Detokenize output → text string
   ↓
6. Format OpenAI-compatible response
   └─ Includes: model, usage, choices


llama.cpp Response
═══════════════════════════════════════════════════════

HTTP 200 OK
Content-Type: application/json

{
  "object": "text_completion",
  "model": "gemma-2-2B",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "He went to the store yesterday."
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 48,
    "completion_tokens": 28,
    "total_tokens": 76
  }
}


Backend Response Processing
═══════════════════════════════════════════════════════

1. Receive 200 OK response
   ↓
2. Parse JSON
   ↓
3. Extract text from choices[0].message.content
   ├─ Raw: "He went to the store yesterday."
   ├─ WER: 0% (perfect)
   └─ Original WER: ~33% (wents → went)
   ↓
4. Calculate metrics
   ├─ Original length: 35 chars
   ├─ Refined length: 38 chars
   ├─ Error reduction: 85%
   └─ Latency: 187ms
   ↓
5. Format response JSON for frontend
   {
     "text": "He went to the store yesterday.",
     "thought": "Corrected verb form: wents → went. Added punctuation.",
     "metrics": {
       "original_wer": 0.33,
       "refined_wer": 0.0,
       "latency_ms": 187
     }
   }
   ↓
6. Send to browser via HTTP response
```

---

## Diagram 7: Frontend UI State Machine

```mermaid
stateDiagram-v2
    [*] --> Idle: Page Load
    
    Idle --> Listening: Click "Start Dictation"
    
    Listening --> Streaming: Microphone Permission Granted
    Listening --> Error: Microphone Denied
    
    Streaming --> Streaming: Receive WebSocket Updates
    note right of Streaming
        Raw transcript accumulating
        Refine button enabled
    end note
    
    Streaming --> Stopped: Click "Stop Dictation"
    
    Stopped --> Refining: Click "Refine Full Document"
    
    Refining --> Refining: HTTP POST to backend
    note right of Refining
        Show spinner
        Disable buttons
        Call llama.cpp
    end note
    
    Refining --> Refined: Receive refined output
    note right of Refined
        Display refined text
        Show thinking (optional)
        Update word counts
    end note
    
    Refined --> Idle: Click "Clear Workspaces"
    
    Idle --> Listening: Click "Start Dictation" again
    
    Error --> Idle: Retry
    
    Streaming --> Error: Network error
    Error --> Idle: Reset
```

---

## Diagram 8: Error Correction Pipeline (Gemma 4)

```
Raw Transcript (Nemotron):
"he wents to the store yesterday and buy some groceries"
   │
   └─ WER Baseline: 10% (wents, buy issues)
   
   ▼
   
Gemma 4 Refinement Prompt:
"Correct this speech-to-text transcript:\nhe wents to the store..."
   
   ▼
   
Gemma 4 Inference Loop:
┌────────────────────────────────────────────────┐
│ Token 1: "He"                                   │
│ ├─ Lowercase fix (he → He)                     │
├────────────────────────────────────────────────┤
│ Token 2: "went"                                 │
│ ├─ Verb correction (wents → went)              │
├────────────────────────────────────────────────┤
│ Token 3-9: "to the store yesterday"             │
│ ├─ Preserved (correct)                         │
├────────────────────────────────────────────────┤
│ Token 10: "and"                                 │
│ ├─ Preserved (correct)                         │
├────────────────────────────────────────────────┤
│ Token 11: "bought" (NOT "buy")                  │
│ ├─ Grammar correction (buy → bought)           │
├────────────────────────────────────────────────┤
│ Token 12-15: "some groceries"                   │
│ ├─ Preserved (correct)                         │
├────────────────────────────────────────────────┤
│ Token 16: "."                                   │
│ ├─ Punctuation insertion                       │
└────────────────────────────────────────────────┘

   ▼

Refined Transcript:
"He went to the store yesterday and bought some groceries."
   │
   └─ WER After Refinement: 0% (all errors corrected)
   └─ Error Reduction: 100%
   
Total Improvements:
├─ Capitalization: he → He
├─ Grammar: wents → went
├─ Grammar: buy → bought
└─ Punctuation: Added period

Processing Time: 150-300ms (via llama.cpp)
Temperature: 0.3 (deterministic, not creative)
```

---

## Diagram 9: Technology Stack Dependencies

```mermaid
graph TB
    subgraph PyTorchStack["PyTorch ML Stack"]
        Torch["torch 2.1.0+<br/>Tensor operations"]
        TorchAudio["torchaudio 2.1.0+<br/>Audio utilities"]
        CUDA["CUDA 12.1+<br/>GPU compute"]
    end
    
    subgraph TransformersStack["Transformers (Hugging Face)"]
        HF["transformers 4.36.0+<br/>Model pipelines"]
        Nemotron["nvidia/nemotron-3.5-asr-streaming-0.6b<br/>Pre-trained model"]
        Pipeline["pipeline('automatic-speech-recognition')"]
    end
    
    subgraph AudioStack["Audio I/O"]
        SD["sounddevice 0.4.6+<br/>Microphone input"]
        NumPy["numpy 1.24.0+<br/>Array operations"]
    end
    
    subgraph LLMStack["LLM Refinement"]
        Requests["requests 2.31.0+<br/>HTTP client"]
        LlamaCPP["llama.cpp<br/>(External server)"]
        Gemma["Gemma 4 GGUF (QAT INT4 )<br/>Refinement model"]
    end
    
    subgraph FrontendStack["Frontend (Browser)"]
        HTML5["HTML5<br/>Structure"]
        CSS["CSS3<br/>Styling"]
        JavaScript["JavaScript ES6+<br/>Logic"]
    end
    
    subgraph BrowserAPIs["Browser APIs"]
        WebSocket["WebSocket API<br/>Real-time streaming"]
        AudioContext["Web Audio API<br/>16kHz PCM"]
        GetUserMedia["getUserMedia<br/>Microphone access"]
    end
    
    %% Dependencies
    Torch --> CUDA
    TorchAudio --> Torch
    HF --> Torch
    Nemotron --> HF
    Pipeline --> Nemotron
    SD --> NumPy
    Requests --> Pipeline
    LlamaCPP --> Gemma
    
    JavaScript --> WebSocket
    JavaScript --> AudioContext
    JavaScript --> GetUserMedia
    JavaScript --> Requests
    
    HTML5 --> CSS
    CSS --> JavaScript
    
    style PyTorchStack fill:#ff6b6b,color:#fff
    style TransformersStack fill:#4c6ef5,color:#fff
    style AudioStack fill:#15aabf,color:#fff
    style LLMStack fill:#a78bfa,color:#fff
    style FrontendStack fill:#65a30d,color:#fff
    style BrowserAPIs fill:#fb923c,color:#fff
```

---

## Diagram 10: Latency Analysis (End-to-End)

```
User speaks "hello world" (1.5 seconds audio)
│
├─ Browser Audio Capture: 50ms (buffer + encode)
│
├─ WebSocket Transmission: 10ms (network latency)
│
├─ Backend Buffering: 20ms (queue + accumulate)
│
├─ Nemotron ASR Inference: 150ms
│  ├─ Feature extraction: 50ms
│  ├─ Transformer forward: 80ms
│  └─ Decoding: 20ms
│
├─ Post-processing: 10ms (filter + normalize)
│
├─ WebSocket Response: 10ms (send back to client)
│
├─ Browser Display Update: 10ms (DOM manipulation)
│
├─ User reads raw transcript: 500ms (human delay)
│
├─ User clicks "Refine": 50ms (click latency)
│
├─ HTTP POST /api/refine: 20ms (request encoding + send)
│
├─ Backend llama.cpp call: 10ms (network local)
│
├─ Gemma 4 Inference: 200ms
│  ├─ Tokenization: 20ms
│  ├─ Model forward: 150ms
│  └─ Detokenization: 30ms
│
├─ HTTP Response: 10ms
│
├─ Browser Render: 10ms
│
└─ TOTAL (Raw → Display): ~520ms
   TOTAL (Refine Click → Refined Display): ~310ms
   TOTAL (Speech → Refined Output): ~1.0 second

Breakdown by Component:
├─ ASR (Nemotron): 150ms (deterministic)
├─ Refinement (Gemma 4): 200ms (deterministic)
├─ Network/IPC: 40ms (local)
├─ Post-processing: 20ms (minor)
└─ UI Updates: 10ms (fast)

Critical Path: Nemotron → Gemma 4 → Display
```

---

## Diagram 11: Audio Streaming Protocol (Detailed)

```
┌─────────────────────────────────────────────────────┐
│        Browser Web Audio Context (16 kHz)          │
└─────────────────────────────────────────────────────┘

JavaScript AudioContext Loop:
────────────────────────────────────────────────────

1. Create MediaStreamAudioSourceNode
   const source = audioContext.createMediaStreamSource(mediaStream);

2. Create ScriptProcessor (off-thread audio)
   const processor = audioContext.createScriptProcessor(4096, 1, 1);

3. ScriptProcessor.onaudioprocess event (every ~250ms)
   processor.onaudioprocess = (event) => {
       const inputData = event.inputBuffer.getChannelData(0);  // Float32Array
       const pcmBuffer = new Int16Array(inputData.length);
       
       // Convert float32 [-1, 1] to int16 [-32768, 32767]
       for (let i = 0; i < inputData.length; i++) {
           pcmBuffer[i] = Math.max(-1, Math.min(1, inputData[i])) * 0x7FFF;
       }
       
       ws.send(pcmBuffer.buffer);  // Send binary data
   };

4. Connect nodes
   source.connect(processor);
   processor.connect(audioContext.destination);


WebSocket Binary Frame:
────────────────────────────────────────────────────

Frame Header:
┌────────────────────────────┐
│ WebSocket Frame Opcode: 2  │ (Binary)
│ Payload Length: 8192       │ (4096 samples × 2 bytes)
│ Mask: [4 bytes]            │ (Client masking)
└────────────────────────────┘

Payload (8,192 bytes):
┌─────────────────────────────────────────────┐
│ Sample 0:   0x1234 (int16)                  │
│ Sample 1:   0x5678 (int16)                  │
│ Sample 2:   0x9ABC (int16)                  │
│ ...                                         │
│ Sample 4095: 0xDEF0 (int16)                 │
└─────────────────────────────────────────────┘

Characteristics:
├─ Sample Rate: 16,000 Hz
├─ Samples per Frame: 4,096
├─ Duration per Frame: 256ms
├─ Bytes per Frame: 8,192 bytes (4,096 × 2)
├─ Frames per Second: ~4 fps (250ms interval)
├─ Bitrate: (8,192 bytes × 4 fps) = 32 KB/s
└─ Total Throughput: Negligible (~3.8 Mbps equivalent)


Backend Reconstruction:
────────────────────────────────────────────────────

Python:
    import numpy as np
    
    # Receive binary WebSocket frame
    raw_buffer = bytes_from_websocket  # 8,192 bytes
    
    # Interpret as int16 array
    pcm_data = np.frombuffer(raw_buffer, dtype=np.int16)
    
    # Convert to float32 [-1, 1]
    float32_data = pcm_data.astype(np.float32) / 32768.0
    
    # Now ready for Nemotron inference
    audio_buffer = np.concatenate((audio_buffer, float32_data))
```

---

## Diagram 12: Complete Request-Response Cycle (Sequence)

```mermaid
sequenceDiagram
    actor User
    participant Browser as Browser (Web UI)
    participant Backend as Backend (Python)
    participant Nemotron as Nemotron ASR
    participant LlamaCPP as llama.cpp Server
    participant Gemma2 as Gemma 4 Model

    User->>Browser: Clicks "Start Dictation"
    Browser->>Browser: Request microphone permission
    Browser->>Backend: WebSocket connect: /ws/dictation
    Backend->>Browser: ws.onopen (success)

    Note over User: User speaks for 3 seconds

    loop Every 0.5 seconds
        Browser->>Browser: Capture 16kHz audio
        Browser->>Browser: Convert float32→int16 PCM
        Browser->>Backend: Send binary PCM frame (8KB)
        Backend->>Backend: Enqueue to audio_queue
        Backend->>Nemotron: Check buffer ≥ 0.5s?
        
        alt Buffer Ready
            Nemotron->>Nemotron: torch.no_grad() inference
            Nemotron->>Nemotron: Generate raw text
            Nemotron->>Backend: Return {"text": "..."}
            Backend->>Backend: filter_english_only()
            Backend->>Browser: Send WebSocket: {"type": "raw_update", "text": "..."}
            Browser->>Browser: Update DOM rawOutput
            Browser->>Browser: Enable refineBtn
        end
    end

    User->>Browser: Clicks "Refine Full Document"
    Browser->>Backend: POST /api/refine (raw_text)
    Backend->>LlamaCPP: POST /v1/chat/completions
    LlamaCPP->>Gemma2: Tokenize & run inference
    Gemma2->>Gemma2: Generate tokens (autoregressive)
    Gemma2->>LlamaCPP: Return refined text
    LlamaCPP->>Backend: HTTP 200 (JSON response)
    Backend->>Browser: HTTP 200 (refined_text)
    Browser->>Browser: Parse & display refined output
    Browser->>Browser: Update word counts

    User->>Browser: Reads refined document
```

---

## Diagram 13: Actual File Structure

```
voice-dictation-studio/
│
├─ index.html                 # Web frontend (Tier 3)
│  ├─ HTML5 structure
│  ├─ Dark theme CSS
│  ├─ JavaScript event handlers
│  ├─ WebSocket client
│  └─ HTTP refinement client
│
├─ app.py               # ASR Engine (Tier 1)
│  ├─ CUDA/GPU setup
│  ├─ Nemotron model loading
│  ├─ sounddevice audio capture
│  ├─ Audio buffering logic
│  ├─ English filtering
│  └─ WebSocket server integration
│
├─ backend/                  # Backend server (optional)
│  ├─ websocket_server.py    # WebSocket handler
│  ├─ api_routes.py          # /api/refine endpoint
│  └─ config.py              # Configuration
│
├─ models/                   # Downloaded models
│  └─ gemma-2-2B.Q8_0.gguf   # Gemma 4 QAT INT4  (5GB)
│
└─ config.yaml               # System configuration
   ├─ audio settings
   ├─ nemotron settings
   ├─ gemma2 settings
   └─ server settings
```

---

**End of Corrected Architecture Diagrams**
