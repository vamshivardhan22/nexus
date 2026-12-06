"""SQLite + FTS5 persistence layer for NEXUS sessions, memory notes, tasks, and telemetry."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class NexusStore:
    """Thread-safe SQLite store with full-text search for personal memory."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.executescript(
                """
                PRAGMA journal_mode=WAL;
                PRAGMA foreign_keys=ON;

                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    input_mode TEXT NOT NULL DEFAULT 'text',
                    intent TEXT DEFAULT '',
                    provider TEXT DEFAULT '',
                    model TEXT DEFAULT '',
                    stt_ms REAL DEFAULT 0,
                    latency_ms REAL DEFAULT 0,
                    tokens_in INTEGER DEFAULT 0,
                    tokens_out INTEGER DEFAULT 0,
                    cost_usd REAL DEFAULT 0,
                    trace_json TEXT DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS notes (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tags TEXT DEFAULT '',
                    source_session TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
                    note_id UNINDEXED,
                    title,
                    content,
                    tags
                );

                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    priority TEXT NOT NULL DEFAULT 'medium',
                    status TEXT NOT NULL DEFAULT 'open',
                    source_session TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # --- Sessions ---

    def ensure_session(self, session_id: str | None = None, title: str = "New Session") -> dict[str, Any]:
        sid = session_id or uuid.uuid4().hex[:12]
        now = utc_now()
        with self._lock:
            row = self._conn.execute("SELECT * FROM sessions WHERE id = ?", (sid,)).fetchone()
            if row:
                return dict(row)
            self._conn.execute(
                "INSERT INTO sessions (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (sid, title, now, now),
            )
            self._conn.commit()
            return {"id": sid, "title": title, "created_at": now, "updated_at": now}

    def list_sessions(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT s.*, COUNT(m.id) AS message_count
                FROM sessions s
                LEFT JOIN messages m ON m.session_id = s.id
                GROUP BY s.id
                ORDER BY s.updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def update_session_title(self, session_id: str, title: str) -> None:
        clean = title.strip()[:80] or "Session"
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
                (clean, utc_now(), session_id),
            )
            self._conn.commit()

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            self._conn.commit()
            return cur.rowcount > 0

    # --- Messages ---

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        *,
        input_mode: str = "text",
        intent: str = "",
        provider: str = "",
        model: str = "",
        stt_ms: float = 0.0,
        latency_ms: float = 0.0,
        tokens_in: int = 0,
        tokens_out: int = 0,
        cost_usd: float = 0.0,
        trace: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.ensure_session(session_id)
        mid = uuid.uuid4().hex[:12]
        now = utc_now()
        trace_str = json.dumps(trace or {})
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO messages (
                    id, session_id, role, content, input_mode, intent, provider, model,
                    stt_ms, latency_ms, tokens_in, tokens_out, cost_usd, trace_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mid,
                    session_id,
                    role,
                    content,
                    input_mode,
                    intent,
                    provider,
                    model,
                    stt_ms,
                    latency_ms,
                    tokens_in,
                    tokens_out,
                    cost_usd,
                    trace_str,
                    now,
                ),
            )
            self._conn.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id))
            self._conn.commit()
        return {
            "id": mid,
            "session_id": session_id,
            "role": role,
            "content": content,
            "input_mode": input_mode,
            "intent": intent,
            "provider": provider,
            "model": model,
            "stt_ms": stt_ms,
            "latency_ms": latency_ms,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "cost_usd": cost_usd,
            "trace": trace or {},
            "created_at": now,
        }

    def get_messages(self, session_id: str, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM messages
                WHERE session_id = ?
                ORDER BY created_at ASC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                try:
                    d["trace"] = json.loads(d.pop("trace_json") or "{}")
                except json.JSONDecodeError:
                    d["trace"] = {}
                out.append(d)
            return out

    # --- Memory Notes (FTS5) ---

    def save_note(
        self,
        title: str,
        content: str,
        tags: list[str] | None = None,
        source_session: str = "",
    ) -> dict[str, Any]:
        nid = uuid.uuid4().hex[:10]
        now = utc_now()
        tag_str = ", ".join(t.strip() for t in (tags or []) if t.strip())
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO notes (id, title, content, tags, source_session, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (nid, title.strip() or "Untitled Note", content.strip(), tag_str, source_session, now, now),
            )
            self._conn.execute(
                "INSERT INTO notes_fts (note_id, title, content, tags) VALUES (?, ?, ?, ?)",
                (nid, title.strip(), content.strip(), tag_str),
            )
            self._conn.commit()
        return {
            "id": nid,
            "title": title.strip() or "Untitled Note",
            "content": content.strip(),
            "tags": tag_str,
            "source_session": source_session,
            "created_at": now,
        }

    def search_notes(self, query: str = "", limit: int = 20) -> list[dict[str, Any]]:
        q = query.strip()
        with self._lock:
            if not q:
                rows = self._conn.execute(
                    "SELECT * FROM notes ORDER BY updated_at DESC LIMIT ?", (limit,)
                ).fetchall()
                return [dict(r) for r in rows]

            # Build safe FTS5 token query
            tokens = ["".join(ch for ch in tok if ch.isalnum() or ch in "_-") for tok in q.split()]
            tokens = [t for t in tokens if t]
            if not tokens:
                rows = self._conn.execute(
                    "SELECT * FROM notes ORDER BY updated_at DESC LIMIT ?", (limit,)
                ).fetchall()
                return [dict(r) for r in rows]

            fts_expr = " OR ".join(f'"{t}"*' for t in tokens)
            try:
                rows = self._conn.execute(
                    """
                    SELECT n.*
                    FROM notes_fts f
                    JOIN notes n ON n.id = f.note_id
                    WHERE notes_fts MATCH ?
                    ORDER BY rank
                    LIMIT ?
                    """,
                    (fts_expr, limit),
                ).fetchall()
                return [dict(r) for r in rows]
            except sqlite3.OperationalError:
                like = f"%{q}%"
                rows = self._conn.execute(
                    "SELECT * FROM notes WHERE title LIKE ? OR content LIKE ? ORDER BY updated_at DESC LIMIT ?",
                    (like, like, limit),
                ).fetchall()
                return [dict(r) for r in rows]

    def delete_note(self, note_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM notes WHERE id = ?", (note_id,))
            self._conn.execute("DELETE FROM notes_fts WHERE note_id = ?", (note_id,))
            self._conn.commit()
            return cur.rowcount > 0

    # --- Tasks ---

    def create_task(
        self,
        title: str,
        priority: str = "medium",
        source_session: str = "",
    ) -> dict[str, Any]:
        tid = uuid.uuid4().hex[:10]
        now = utc_now()
        prio = priority.lower() if priority.lower() in {"low", "medium", "high"} else "medium"
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO tasks (id, title, priority, status, source_session, created_at, updated_at)
                VALUES (?, ?, ?, 'open', ?, ?, ?)
                """,
                (tid, title.strip(), prio, source_session, now, now),
            )
            self._conn.commit()
        return {
            "id": tid,
            "title": title.strip(),
            "priority": prio,
            "status": "open",
            "source_session": source_session,
            "created_at": now,
        }

    def list_tasks(self, status: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            if status in {"open", "done"}:
                rows = self._conn.execute(
                    "SELECT * FROM tasks WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM tasks ORDER BY CASE status WHEN 'open' THEN 0 ELSE 1 END, created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def update_task_status(self, task_id: str, status: str) -> dict[str, Any] | None:
        if status not in {"open", "done"}:
            return None
        with self._lock:
            self._conn.execute(
                "UPDATE tasks SET status = ?, updated_at = ? WHERE id = ?",
                (status, utc_now(), task_id),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            return dict(row) if row else None

    def delete_task(self, task_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
            self._conn.commit()
            return cur.rowcount > 0

    # --- Telemetry ---

    def get_telemetry(self) -> dict[str, Any]:
        with self._lock:
            agg = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS total_responses,
                    COALESCE(SUM(tokens_in), 0) AS total_tokens_in,
                    COALESCE(SUM(tokens_out), 0) AS total_tokens_out,
                    COALESCE(SUM(cost_usd), 0.0) AS total_cost_usd,
                    COALESCE(AVG(NULLIF(latency_ms, 0)), 0.0) AS avg_latency_ms,
                    COALESCE(AVG(NULLIF(stt_ms, 0)), 0.0) AS avg_stt_ms
                FROM messages
                WHERE role = 'assistant'
                """
            ).fetchone()

            by_intent = self._conn.execute(
                """
                SELECT intent, COUNT(*) AS count
                FROM messages
                WHERE role = 'assistant' AND intent != ''
                GROUP BY intent
                ORDER BY count DESC
                """
            ).fetchall()

            by_provider = self._conn.execute(
                """
                SELECT provider, COUNT(*) AS count, COALESCE(SUM(tokens_out), 0) AS tokens_out
                FROM messages
                WHERE role = 'assistant' AND provider != ''
                GROUP BY provider
                ORDER BY count DESC
                """
            ).fetchall()

            voice_count = self._conn.execute(
                "SELECT COUNT(*) AS c FROM messages WHERE role = 'user' AND input_mode = 'voice'"
            ).fetchone()["c"]
            text_count = self._conn.execute(
                "SELECT COUNT(*) AS c FROM messages WHERE role = 'user' AND input_mode = 'text'"
            ).fetchone()["c"]
            open_tasks = self._conn.execute(
                "SELECT COUNT(*) AS c FROM tasks WHERE status = 'open'"
            ).fetchone()["c"]
            notes_count = self._conn.execute("SELECT COUNT(*) AS c FROM notes").fetchone()["c"]

            total_in = int(agg["total_tokens_in"])
            total_out = int(agg["total_tokens_out"])
            actual_cost = float(agg["total_cost_usd"])
            # Baseline comparison: if every token had been sent to an unrouted flagship model (~$5/1M in, $15/1M out)
            baseline_cost = (total_in * 5.0 + total_out * 15.0) / 1_000_000.0
            estimated_savings = max(0.0, baseline_cost - actual_cost)

            return {
                "total_responses": int(agg["total_responses"]),
                "total_tokens_in": total_in,
                "total_tokens_out": total_out,
                "total_cost_usd": round(actual_cost, 6),
                "estimated_savings_usd": round(estimated_savings, 6),
                "avg_latency_ms": round(float(agg["avg_latency_ms"]), 1),
                "avg_stt_ms": round(float(agg["avg_stt_ms"]), 1),
                "voice_interactions": int(voice_count),
                "text_interactions": int(text_count),
                "open_tasks": int(open_tasks),
                "stored_notes": int(notes_count),
                "intents": [dict(r) for r in by_intent],
                "providers": [dict(r) for r in by_provider],
            }
