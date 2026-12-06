"""Automated test suite for NEXUS Personal AI Orchestration Platform."""

from __future__ import annotations

import base64
import io
import json
import struct
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.router import IntentRouter
from app.storage import NexusStore
from app.tools import ToolKit, safe_eval_math
from app.whisper_engine import TranscriptionResult


def _make_settings(tmp_path: Path) -> Settings:
    ws = tmp_path / "workspace"
    ws.mkdir(exist_ok=True)
    (ws / "sample.py").write_text("def hello():\n    return 'world'\n", encoding="utf-8")
    return Settings(
        openai_api_key="",
        gemini_api_key="",
        anthropic_api_key="",
        ollama_base_url="http://127.0.0.1:19999",
        db_path=tmp_path / "test_nexus.db",
        workspace_root=ws,
    )


def _silent_wav_bytes(duration_s: float = 0.4, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    n_frames = int(duration_s * sample_rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack("<" + "h" * n_frames, *([0] * n_frames)))
    return buf.getvalue()


def test_intent_router_classification_and_overrides(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    cfg.anthropic_api_key = "test-ant"
    cfg.gemini_api_key = "test-gem"
    router = IntentRouter()
    avail = cfg.available_providers()

    d_code = router.route("Debug this Python FastAPI WebSocket traceback", cfg, available_providers=avail)
    assert d_code.intent == "code_engineering"
    assert d_code.selected_provider == "anthropic"

    d_math = router.route("Calculate 1250 * 12 + 400", cfg, available_providers=avail)
    assert d_math.intent == "math_analysis"

    d_council = router.route("/council Compare Redis vs SQLite", cfg, available_providers=avail)
    assert d_council.council_mode is True
    assert len(d_council.council_providers) >= 2

    d_pin = router.route("@gemini Summarize my notes", cfg, available_providers=avail)
    assert d_pin.selected_provider == "gemini"
    assert d_pin.cleaned_prompt == "Summarize my notes"


def test_safe_eval_math_and_sandbox_protection(tmp_path: Path) -> None:
    assert safe_eval_math("(100 + 25) * 4") == 500
    assert safe_eval_math("sqrt(144) + 2^3") == 20

    with pytest.raises(ValueError):
        safe_eval_math("__import__('os').system('echo hacked')")

    with pytest.raises(ValueError):
        safe_eval_math("2 ** 99999")


@pytest.mark.asyncio
async def test_toolkit_memory_tasks_and_workspace_sandbox(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    store = NexusStore(cfg.db_path)
    kit = ToolKit(store, cfg.workspace_root)

    res_note = await kit.execute(
        "save_note",
        {"title": "NEXUS Protocol", "content": "WebSockets stream stt.done and llm.delta", "tags": ["arch"]},
    )
    assert res_note["ok"] is True

    res_search = await kit.execute("search_notes", {"query": "WebSockets"})
    assert res_search["ok"] is True
    assert len(res_search["output"]) == 1

    res_task = await kit.execute("create_task", {"title": "Ship NEXUS v0.1", "priority": "high"})
    assert res_task["ok"] is True
    tid = res_task["output"]["id"]

    res_done = await kit.execute("complete_task", {"task_id": tid})
    assert res_done["ok"] is True
    assert res_done["output"]["status"] == "done"

    res_read = await kit.execute("workspace_read", {"path": "sample.py"})
    assert res_read["ok"] is True
    assert "def hello" in res_read["output"]["preview"]

    res_escape = await kit.execute("workspace_read", {"path": "../outside.txt"})
    assert res_escape["ok"] is False
    assert "Access denied" in res_escape["summary"]
    store.close()


def test_api_rest_and_websocket_streaming(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    app = create_app(cfg)

    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        assert health["providers"]["local-sandbox"] is True

        # WebSocket math + tool execution + streaming
        with client.websocket_connect("/ws/default") as ws:
            ws.send_text(json.dumps({"type": "text", "content": "Calculate (500 * 4) + 250"}))
            events = []
            while True:
                ev = json.loads(ws.receive_text())
                events.append(ev)
                if ev["type"] == "llm.done":
                    break

            types = [e["type"] for e in events]
            assert "user.accepted" in types
            assert "intent.routed" in types
            assert "tool.result" in types
            assert "llm.delta" in types
            tool_ev = next(e for e in events if e["type"] == "tool.result")
            assert tool_ev["output"]["result"] == 2250

            # WebSocket Council mode
            ws.send_text(json.dumps({"type": "text", "content": "Evaluate caching options", "council": True}))
            c_events = []
            while True:
                ev = json.loads(ws.receive_text())
                c_events.append(ev)
                if ev["type"] == "llm.done":
                    break
            c_types = [e["type"] for e in c_events]
            assert "council.start" in c_types
            assert "council.member_delta" in c_types
            done_ev = next(e for e in c_events if e["type"] == "llm.done")
            assert len(done_ev["message"]["trace"]["council_members"]) == 3

        telemetry = client.get("/api/telemetry").json()
        assert telemetry["total_responses"] == 2


def test_websocket_voice_audio_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _make_settings(tmp_path)
    app = create_app(cfg)

    async def fake_transcribe(audio_bytes: bytes, filename: str, settings: Settings) -> TranscriptionResult:
        assert len(audio_bytes) > 44
        return TranscriptionResult(
            text="Remember that Whisper voice routing works end to end",
            language="en",
            duration_s=0.4,
            latency_ms=42.5,
            engine="faster-whisper:tiny",
        )

    monkeypatch.setattr(app.state.whisper, "transcribe_bytes", fake_transcribe)

    wav_b64 = base64.b64encode(_silent_wav_bytes()).decode("ascii")
    with TestClient(app) as client:
        with client.websocket_connect("/ws/voice-test") as ws:
            ws.send_text(json.dumps({"type": "audio", "data_b64": wav_b64, "filename": "memo.wav"}))
            events = []
            while True:
                ev = json.loads(ws.receive_text())
                events.append(ev)
                if ev["type"] == "llm.done":
                    break
            types = [e["type"] for e in events]
            assert "stt.start" in types
            assert "stt.done" in types
            assert "tool.result" in types
            notes = client.get("/api/notes").json()
            assert any("Whisper voice routing" in n["content"] for n in notes)
