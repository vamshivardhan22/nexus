# NEXUS — Personal AI Orchestration Platform

> **Python · WebSockets · Whisper · Multi-Model LLM APIs · SQLite FTS5**

**NEXUS** is a voice-first, observable personal AI orchestration platform that unifies speech transcription, deterministic + heuristic intent routing, safe local tool execution, persistent personal memory, and real-time multi-model streaming over WebSockets.

Instead of hiding AI calls behind a black-box spinner, NEXUS turns every text or voice interaction into a transparent, auditable execution pipeline.

---

## What Makes NEXUS Distinct

1. **Glass-Box Execution Trace (Real-Time WebSocket Pipeline)**
   Every interaction streams live telemetry stages to the UI:
   `Whisper STT` &rarr; `Intent Router` &rarr; `Safe Tools & Memory` &rarr; `Token-by-Token Stream`.
   Each assistant response carries its exact intent confidence, routed model, tool outputs, latency (ms), token count, and estimated USD cost.

2. **AI Council Mode (`/council`)**
   Dispatch a prompt in parallel across multiple configured LLM providers (or distinct specialist personas in single-key/local mode), stream each perspective live side-by-side, and synthesize a unified consensus recommendation.

3. **Voice-to-Action Command Center (Whisper STT + Live Waveform)**
   - Push-to-talk microphone recording with real-time Web Audio waveform visualization
   - Drag/upload `.wav`, `.mp3`, `.webm`, `.ogg`, `.m4a` audio files
   - Supports **offline `faster-whisper`** (zero API cost) or **OpenAI Whisper API**
   - Automatically extracts action items & memory notes from spoken voice memos

4. **Personal OS Layer (SQLite + FTS5 Second Brain)**
   - **Memory Notes**: Full-text indexed (`FTS5`) personal knowledge automatically injected as context into relevant future queries
   - **Actionable Task Board**: Tasks created via chat, voice memos, or UI with priority tracking
   - **Safe Local Tools**: AST-whitelisted math/budget calculator, sandboxed workspace inspector, live web lookup, and datetime grounding

5. **Zero-Friction Local Sandbox Mode + Multi-Provider Hot-Swap**
   Works immediately out of the box with zero API keys (running real Whisper STT, SQLite FTS5 memory, safe tools, and WebSocket streaming), and upgrades seamlessly when you add `GEMINI_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or local `Ollama`.

---

## Architecture

```mermaid
flowchart LR
    U[Browser UI / CLI] <-->|WebSocket + REST| API[FastAPI Server]
    API --> STT[Whisper Engine: faster-whisper / OpenAI]
    STT --> IR[Intent Router & /council]
    IR --> TOOLS[Safe ToolKit: AST Math, FTS5 Notes, Tasks, Workspace]
    IR --> LLM[Streaming Adapters: Gemini, OpenAI, Claude, Ollama, Local Sandbox]
    TOOLS --> DB[(SQLite + FTS5 + Telemetry)]
    LLM --> API
```

---

## Quick Start

### 1. Install Dependencies
```bash
cd nexus
pip install -e ".[dev]"
```

### 2. Configure (Optional)
NEXUS runs immediately in **Local Sandbox Mode** without keys. To enable cloud LLMs:
```bash
cp .env.example .env
# Add one or more of: GEMINI_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY
```

### 3. Run the Server
```bash
python cli.py serve
```
Open **http://127.0.0.1:8000** in your browser.

### 4. Optional One-Shot CLI
```bash
python cli.py ask "Calculate (50000 * 0.15) / 1000"
python cli.py ask --council "Compare WebSockets vs SSE for real-time voice AI"
```

---

## WebSocket Event Protocol (`/ws/{session_id}`)

**Client &rarr; Server**
- `{"type": "text", "content": "...", "provider": null, "council": false}`
- `{"type": "audio", "data_b64": "...", "filename": "mic.webm", "council": false}`
- `{"type": "cancel"}`

**Server &rarr; Client**
- `stt.start` / `stt.done` (transcript, language, duration, Whisper latency)
- `intent.routed` (intent, confidence, provider, model, reason, fallback chain)
- `tool.start` / `tool.result` / `state.sync`
- `council.start` / `council.member_start` / `council.member_delta` / `council.member_done`
- `llm.start` / `llm.delta` / `llm.done` (persisted message + live session telemetry)

---

## Running Tests

```bash
pytest -v
```
