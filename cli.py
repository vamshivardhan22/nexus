"""CLI launcher & quick terminal client for NEXUS."""

from __future__ import annotations

import argparse
import asyncio
import json

import uvicorn

from app.config import Settings
from app.orchestrator import NexusOrchestrator
from app.storage import NexusStore
from app.whisper_engine import WhisperEngine


async def _run_once(prompt: str, provider: str | None, council: bool) -> None:
    cfg = Settings()
    store = NexusStore(cfg.db_path)
    whisper = WhisperEngine()
    orch = NexusOrchestrator(cfg, store, whisper)

    async def emit(ev: dict) -> None:
        t = ev.get("type")
        if t == "intent.routed":
            print(
                f"[NEXUS] intent={ev['intent']} ({ev['confidence']}) -> "
                f"{ev['provider']}:{ev['model']} | {ev['reason']}"
            )
        elif t == "tool.result":
            print(f"  [tool:{ev['tool']}] {ev['summary']}")
        elif t == "llm.delta":
            print(ev["delta"], end="", flush=True)
        elif t == "llm.done":
            print(f"\n\n[Done] {ev['latency_ms']} ms")

    try:
        await orch.process_turn(
            session_id="cli",
            emit=emit,
            text_input=prompt,
            forced_provider=provider,
            council_mode=council,
        )
    finally:
        store.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="NEXUS — Personal AI Orchestration Platform")
    sub = parser.add_subparsers(dest="cmd")

    serve_p = sub.add_parser("serve", help="Start the NEXUS WebSocket & Web UI server")
    serve_p.add_argument("--host", default=None)
    serve_p.add_argument("--port", type=int, default=None)

    ask_p = sub.add_parser("ask", help="Run a one-shot prompt through the orchestrator")
    ask_p.add_argument("prompt", nargs="+", help="Prompt text")
    ask_p.add_argument("--provider", default=None)
    ask_p.add_argument("--council", action="store_true")

    args = parser.parse_args()
    cfg = Settings()

    if args.cmd == "ask":
        asyncio.run(_run_once(" ".join(args.prompt), args.provider, args.council))
    else:
        host = getattr(args, "host", None) or cfg.host
        port = getattr(args, "port", None) or cfg.port
        uvicorn.run("app.main:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
