"""FastAPI + WebSocket server for NEXUS Personal AI Orchestration Platform."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .config import Settings
from .orchestrator import NexusOrchestrator
from .providers import check_ollama_online
from .storage import NexusStore
from .whisper_engine import WhisperEngine

STATIC_DIR = Path(__file__).resolve().parent / "static"


class SessionCreate(BaseModel):
    title: str = "New Session"


class TaskCreate(BaseModel):
    title: str
    priority: str = "medium"


class TaskPatch(BaseModel):
    status: str


class NoteCreate(BaseModel):
    title: str
    content: str
    tags: list[str] = []


class RuntimeConfigUpdate(BaseModel):
    openai_api_key: str | None = None
    gemini_api_key: str | None = None
    anthropic_api_key: str | None = None
    ollama_base_url: str | None = None
    cost_mode: str | None = None
    whisper_mode: str | None = None
    whisper_model: str | None = None


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings()
    store = NexusStore(cfg.db_path)
    whisper = WhisperEngine()
    orchestrator = NexusOrchestrator(cfg, store, whisper)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        store.ensure_session("default", "Command Center")
        yield
        store.close()

    app = FastAPI(title="NEXUS — Personal AI Orchestration Platform", version="0.1.0", lifespan=lifespan)
    app.state.settings = cfg
    app.state.store = store
    app.state.whisper = whisper
    app.state.orchestrator = orchestrator

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        ollama_ok = await check_ollama_online(cfg.ollama_base_url)
        return {
            "status": "ok",
            "version": "0.1.0",
            "cost_mode": cfg.cost_mode,
            "whisper": {
                "mode": cfg.whisper_mode,
                "model": cfg.whisper_model,
                "local_available": whisper.local_available(),
                "openai_available": bool(cfg.openai_api_key),
            },
            "providers": {
                "gemini": bool(cfg.gemini_api_key),
                "openai": bool(cfg.openai_api_key),
                "anthropic": bool(cfg.anthropic_api_key),
                "ollama": ollama_ok,
                "local-sandbox": True,
            },
            "active_providers": cfg.available_providers(ollama_online=ollama_ok),
        }

    @app.post("/api/config/runtime")
    async def update_runtime_config(body: RuntimeConfigUpdate) -> dict[str, Any]:
        if body.openai_api_key is not None:
            cfg.openai_api_key = body.openai_api_key.strip()
        if body.gemini_api_key is not None:
            cfg.gemini_api_key = body.gemini_api_key.strip()
        if body.anthropic_api_key is not None:
            cfg.anthropic_api_key = body.anthropic_api_key.strip()
        if body.ollama_base_url is not None:
            cfg.ollama_base_url = body.ollama_base_url.strip()
        if body.cost_mode and body.cost_mode.lower() in {"economy", "balanced", "performance"}:
            cfg.cost_mode = body.cost_mode.lower()
        if body.whisper_mode and body.whisper_mode.lower() in {"auto", "local", "openai"}:
            cfg.whisper_mode = body.whisper_mode.lower()
        if body.whisper_model:
            cfg.whisper_model = body.whisper_model.strip()
        return await health()

    # --- Sessions ---

    @app.get("/api/sessions")
    async def list_sessions() -> list[dict[str, Any]]:
        return store.list_sessions()

    @app.post("/api/sessions")
    async def create_session(body: SessionCreate) -> dict[str, Any]:
        return store.ensure_session(None, body.title)

    @app.get("/api/sessions/{session_id}")
    async def get_session(session_id: str) -> dict[str, Any]:
        sess = store.ensure_session(session_id)
        msgs = store.get_messages(session_id)
        return {"session": sess, "messages": msgs}

    @app.delete("/api/sessions/{session_id}")
    async def delete_session(session_id: str) -> dict[str, bool]:
        if session_id == "default":
            raise HTTPException(status_code=400, detail="Cannot delete default session.")
        return {"deleted": store.delete_session(session_id)}

    # --- Tasks ---

    @app.get("/api/tasks")
    async def list_tasks(status: str | None = None) -> list[dict[str, Any]]:
        return store.list_tasks(status=status)

    @app.post("/api/tasks")
    async def create_task(body: TaskCreate) -> dict[str, Any]:
        if not body.title.strip():
            raise HTTPException(status_code=400, detail="Task title is required.")
        return store.create_task(body.title, priority=body.priority)

    @app.patch("/api/tasks/{task_id}")
    async def patch_task(task_id: str, body: TaskPatch) -> dict[str, Any]:
        updated = store.update_task_status(task_id, body.status)
        if not updated:
            raise HTTPException(status_code=404, detail="Task not found or invalid status.")
        return updated

    @app.delete("/api/tasks/{task_id}")
    async def delete_task(task_id: str) -> dict[str, bool]:
        return {"deleted": store.delete_task(task_id)}

    # --- Notes ---

    @app.get("/api/notes")
    async def list_notes(q: str = "") -> list[dict[str, Any]]:
        return store.search_notes(query=q)

    @app.post("/api/notes")
    async def create_note(body: NoteCreate) -> dict[str, Any]:
        if not body.content.strip():
            raise HTTPException(status_code=400, detail="Note content is required.")
        return store.save_note(body.title, body.content, tags=body.tags)

    @app.delete("/api/notes/{note_id}")
    async def delete_note(note_id: str) -> dict[str, bool]:
        return {"deleted": store.delete_note(note_id)}

    # --- Telemetry & Transcription ---

    @app.get("/api/telemetry")
    async def telemetry() -> dict[str, Any]:
        return store.get_telemetry()

    @app.post("/api/transcribe")
    async def transcribe_audio(file: UploadFile = File(...)) -> dict[str, Any]:
        raw = await file.read()
        if len(raw) > 25 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Audio file exceeds 25 MB limit.")
        try:
            res = await whisper.transcribe_bytes(raw, file.filename or "audio.webm", cfg)
            return {
                "text": res.text,
                "language": res.language,
                "duration_s": res.duration_s,
                "latency_ms": res.latency_ms,
                "engine": res.engine,
                "segments": res.segments,
            }
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- Real-Time WebSocket ---

    @app.websocket("/ws/{session_id}")
    async def websocket_endpoint(websocket: WebSocket, session_id: str) -> None:
        await websocket.accept()
        store.ensure_session(session_id)
        send_lock = asyncio.Lock()
        active_task: asyncio.Task[Any] | None = None

        async def emit(event: dict[str, Any]) -> None:
            async with send_lock:
                await websocket.send_text(json.dumps(event))

        try:
            while True:
                raw_msg = await websocket.receive_text()
                try:
                    payload = json.loads(raw_msg)
                except json.JSONDecodeError:
                    await emit({"type": "error", "message": "Invalid JSON payload."})
                    continue

                msg_type = payload.get("type", "text")
                if msg_type == "ping":
                    await emit({"type": "pong"})
                    continue

                if msg_type == "cancel":
                    if active_task and not active_task.done():
                        active_task.cancel()
                        await emit({"type": "cancelled"})
                    continue

                if active_task and not active_task.done():
                    active_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await active_task

                forced_provider = payload.get("provider") or None
                council_mode = bool(payload.get("council", False))

                async def _run_turn() -> None:
                    try:
                        if msg_type == "audio":
                            b64 = payload.get("data_b64", "")
                            if "," in b64:
                                b64 = b64.split(",", 1)[1]
                            audio_bytes = base64.b64decode(b64)
                            if len(audio_bytes) > 25 * 1024 * 1024:
                                await emit({"type": "error", "message": "Audio exceeds 25 MB limit."})
                                return
                            await orchestrator.process_turn(
                                session_id=session_id,
                                emit=emit,
                                audio_bytes=audio_bytes,
                                audio_filename=str(payload.get("filename", "voice.webm")),
                                forced_provider=forced_provider,
                                council_mode=council_mode,
                            )
                        else:
                            await orchestrator.process_turn(
                                session_id=session_id,
                                emit=emit,
                                text_input=str(payload.get("content", "")),
                                forced_provider=forced_provider,
                                council_mode=council_mode,
                            )
                    except asyncio.CancelledError:
                        await emit({"type": "cancelled"})
                    except Exception as exc:
                        await emit({"type": "error", "message": str(exc)})

                active_task = asyncio.create_task(_run_turn())
        except WebSocketDisconnect:
            if active_task and not active_task.done():
                active_task.cancel()

    return app


app = create_app()
