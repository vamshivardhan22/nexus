"""Whisper speech-to-text engine supporting local faster-whisper and OpenAI Whisper API."""

from __future__ import annotations

import asyncio
import os
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import Settings


@dataclass
class TranscriptionResult:
    text: str
    language: str = "en"
    duration_s: float = 0.0
    latency_ms: float = 0.0
    engine: str = "faster-whisper"
    segments: list[dict[str, Any]] = field(default_factory=list)


class WhisperEngine:
    """Thread-safe lazy-loading Whisper transcription manager."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._local_model: Any = None
        self._loaded_model_name: str = ""

    def local_available(self) -> bool:
        try:
            import faster_whisper  # noqa: F401
            return True
        except ImportError:
            return False

    def _get_local_model(self, model_name: str) -> Any:
        with self._lock:
            if self._local_model is None or self._loaded_model_name != model_name:
                from faster_whisper import WhisperModel

                self._local_model = WhisperModel(
                    model_name,
                    device="cpu",
                    compute_type="int8",
                )
                self._loaded_model_name = model_name
            return self._local_model

    def _transcribe_local_sync(self, audio_path: Path, model_name: str) -> TranscriptionResult:
        t0 = time.perf_counter()
        model = self._get_local_model(model_name)
        segments_iter, info = model.transcribe(str(audio_path), beam_size=1, vad_filter=True)
        segs: list[dict[str, Any]] = []
        texts: list[str] = []
        for s in segments_iter:
            txt = s.text.strip()
            if txt:
                texts.append(txt)
                segs.append({"start": round(s.start, 2), "end": round(s.end, 2), "text": txt})
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return TranscriptionResult(
            text=" ".join(texts).strip(),
            language=getattr(info, "language", "en") or "en",
            duration_s=round(float(getattr(info, "duration", 0.0) or 0.0), 2),
            latency_ms=round(elapsed_ms, 1),
            engine=f"faster-whisper:{model_name}",
            segments=segs,
        )

    def _transcribe_openai_sync(self, audio_path: Path, api_key: str) -> TranscriptionResult:
        from openai import OpenAI

        t0 = time.perf_counter()
        client = OpenAI(api_key=api_key)
        with audio_path.open("rb") as fh:
            resp = client.audio.transcriptions.create(model="whisper-1", file=fh)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        text = getattr(resp, "text", "") or ""
        return TranscriptionResult(
            text=text.strip(),
            language="auto",
            duration_s=0.0,
            latency_ms=round(elapsed_ms, 1),
            engine="openai:whisper-1",
            segments=[],
        )

    async def transcribe_bytes(
        self,
        audio_bytes: bytes,
        filename: str,
        settings: Settings,
    ) -> TranscriptionResult:
        if not audio_bytes:
            raise ValueError("Empty audio payload.")

        suffix = Path(filename or "audio.webm").suffix.lower() or ".webm"
        if suffix not in {".wav", ".mp3", ".webm", ".ogg", ".m4a", ".flac", ".mp4"}:
            suffix = ".webm"

        fd, tmp_name = tempfile.mkstemp(prefix="nexus_stt_", suffix=suffix)
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            tmp_path.write_bytes(audio_bytes)
            mode = settings.whisper_mode

            if mode == "openai" and settings.openai_api_key:
                return await asyncio.to_thread(
                    self._transcribe_openai_sync, tmp_path, settings.openai_api_key
                )

            if self.local_available():
                try:
                    return await asyncio.to_thread(
                        self._transcribe_local_sync, tmp_path, settings.whisper_model
                    )
                except Exception:
                    if settings.openai_api_key:
                        return await asyncio.to_thread(
                            self._transcribe_openai_sync, tmp_path, settings.openai_api_key
                        )
                    raise

            if settings.openai_api_key:
                return await asyncio.to_thread(
                    self._transcribe_openai_sync, tmp_path, settings.openai_api_key
                )

            raise RuntimeError(
                "No Whisper engine available. Install faster-whisper or set OPENAI_API_KEY."
            )
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
