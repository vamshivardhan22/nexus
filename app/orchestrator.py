"""Core NEXUS WebSocket & REST Orchestrator."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Awaitable, Callable

from .config import Settings
from .providers import check_ollama_online, stream_provider
from .router import IntentRouter, RoutingDecision
from .storage import NexusStore
from .tools import ToolKit, plan_automatic_tools
from .whisper_engine import TranscriptionResult, WhisperEngine

EventEmitter = Callable[[dict[str, Any]], Awaitable[None]]

BASE_SYSTEM_PROMPT = """You are NEXUS, a personal AI orchestration assistant.
You combine voice-first clarity, multi-model intelligence, and verified local tool execution.
- Be concise, accurate, structured, and directly actionable.
- When Tool Results are provided below, ground your answer in those exact tool outputs.
- Never invent file contents, calculations, or API executions that did not happen."""


class NexusOrchestrator:
    """Coordinates Whisper STT -> Intent Routing -> Tool Execution -> Real-Time Streaming."""

    def __init__(
        self,
        settings: Settings,
        store: NexusStore,
        whisper: WhisperEngine,
    ) -> None:
        self.settings = settings
        self.store = store
        self.whisper = whisper
        self.router = IntentRouter()
        self.toolkit = ToolKit(store, settings.workspace_root)

    async def process_turn(
        self,
        *,
        session_id: str,
        emit: EventEmitter,
        text_input: str = "",
        audio_bytes: bytes | None = None,
        audio_filename: str = "voice.webm",
        forced_provider: str | None = None,
        council_mode: bool = False,
    ) -> dict[str, Any]:
        t_start = time.perf_counter()
        self.store.ensure_session(session_id)

        stt_result: TranscriptionResult | None = None
        input_mode = "text"
        prompt = text_input.strip()

        # 1. Whisper Speech-to-Text stage
        if audio_bytes is not None:
            input_mode = "voice"
            await emit({"type": "stt.start", "filename": audio_filename, "bytes": len(audio_bytes)})
            stt_result = await self.whisper.transcribe_bytes(audio_bytes, audio_filename, self.settings)
            prompt = stt_result.text.strip()
            await emit(
                {
                    "type": "stt.done",
                    "text": prompt,
                    "language": stt_result.language,
                    "duration_s": stt_result.duration_s,
                    "latency_ms": stt_result.latency_ms,
                    "engine": stt_result.engine,
                }
            )

        if not prompt:
            await emit({"type": "error", "message": "No text or recognizable speech was detected."})
            return {"ok": False, "error": "empty_prompt"}

        # Persist user message and update session title on first message
        existing = self.store.get_messages(session_id, limit=2)
        if not existing:
            self.store.update_session_title(session_id, prompt[:52])

        self.store.add_message(
            session_id,
            "user",
            prompt,
            input_mode=input_mode,
            stt_ms=stt_result.latency_ms if stt_result else 0.0,
        )
        await emit({"type": "user.accepted", "text": prompt, "input_mode": input_mode})

        # 2. Intent Routing stage
        ollama_online = await check_ollama_online(self.settings.ollama_base_url)
        available = self.settings.available_providers(ollama_online=ollama_online)
        decision: RoutingDecision = self.router.route(
            prompt,
            self.settings,
            available_providers=available,
            input_mode=input_mode,
            forced_provider=forced_provider,
            council_mode=council_mode,
        )

        await emit(
            {
                "type": "intent.routed",
                "intent": decision.intent,
                "confidence": decision.confidence,
                "provider": decision.selected_provider,
                "model": decision.selected_model,
                "reason": decision.reason,
                "council_mode": decision.council_mode,
                "council_providers": decision.council_providers,
                "fallback_chain": decision.fallback_chain,
            }
        )

        # 3. Automatic Tool Execution + Memory Context Injection
        tool_calls = plan_automatic_tools(decision.cleaned_prompt, decision.intent, input_mode)
        tool_results: list[dict[str, Any]] = []
        for tool_name, tool_args in tool_calls:
            await emit({"type": "tool.start", "tool": tool_name, "args": tool_args})
            res = await self.toolkit.execute(tool_name, tool_args, session_id=session_id)
            tool_results.append(res)
            await emit({"type": "tool.result", **res})

        if tool_results:
            await emit(
                {
                    "type": "state.sync",
                    "tasks": self.store.list_tasks(limit=25),
                    "notes": self.store.search_notes(limit=20),
                }
            )

        # Retrieve recent conversation + relevant memory notes for context
        history_rows = self.store.get_messages(session_id, limit=10)
        chat_messages = [
            {"role": m["role"], "content": m["content"]}
            for m in history_rows[:-1]
            if m["role"] in {"user", "assistant"}
        ][-6:]

        related_notes = self.store.search_notes(decision.cleaned_prompt, limit=3)
        context_blocks: list[str] = []
        if related_notes:
            notes_txt = "\n".join(f"- [{n['title']}]: {n['content'][:220]}" for n in related_notes)
            context_blocks.append(f"Relevant Personal Memory Notes:\n{notes_txt}")
        if tool_results:
            tools_txt = "\n".join(
                f"- {tr['tool']}: {tr['summary']} | raw={str(tr['output'])[:320]}"
                for tr in tool_results
            )
            context_blocks.append(f"Executed Tool Results:\n{tools_txt}")

        augmented_prompt = decision.cleaned_prompt
        if context_blocks:
            augmented_prompt = "\n\n".join(context_blocks) + f"\n\nUser Request:\n{decision.cleaned_prompt}"
        chat_messages.append({"role": "user", "content": augmented_prompt})

        # 4. Streaming Generation (Standard or Council Mode)
        tier = "heavy" if decision.intent in {"code_engineering", "research_synthesis"} else "standard"

        if decision.council_mode:
            final_payload = await self._run_council(
                session_id=session_id,
                decision=decision,
                chat_messages=chat_messages,
                tool_results=tool_results,
                tier=tier,
                emit=emit,
            )
        else:
            final_payload = await self._run_single(
                decision=decision,
                chat_messages=chat_messages,
                tool_results=tool_results,
                tier=tier,
                emit=emit,
            )

        total_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 1)

        trace = {
            "stt_ms": stt_result.latency_ms if stt_result else 0.0,
            "stt_engine": stt_result.engine if stt_result else "",
            "intent": decision.intent,
            "confidence": decision.confidence,
            "reason": decision.reason,
            "tools": [
                {"tool": t["tool"], "ok": t["ok"], "summary": t["summary"], "duration_ms": t["duration_ms"]}
                for t in tool_results
            ],
            "council_mode": decision.council_mode,
            "council_members": final_payload.get("council_members", []),
        }

        saved_msg = self.store.add_message(
            session_id,
            "assistant",
            final_payload["text"],
            input_mode=input_mode,
            intent=decision.intent,
            provider=final_payload["provider"],
            model=final_payload["model"],
            stt_ms=stt_result.latency_ms if stt_result else 0.0,
            latency_ms=total_latency_ms,
            tokens_in=final_payload["tokens_in"],
            tokens_out=final_payload["tokens_out"],
            cost_usd=final_payload["cost_usd"],
            trace=trace,
        )

        telemetry = self.store.get_telemetry()
        await emit(
            {
                "type": "llm.done",
                "message": saved_msg,
                "latency_ms": total_latency_ms,
                "telemetry": telemetry,
            }
        )
        return {"ok": True, "message": saved_msg, "telemetry": telemetry}

    async def _run_single(
        self,
        *,
        decision: RoutingDecision,
        chat_messages: list[dict[str, str]],
        tool_results: list[dict[str, Any]],
        tier: str,
        emit: EventEmitter,
    ) -> dict[str, Any]:
        last_error = ""
        for provider in decision.fallback_chain:
            model = self.settings.model_for(provider, tier=tier)
            await emit({"type": "llm.start", "provider": provider, "model": model})
            try:
                final_res = None
                async for ev in stream_provider(
                    provider,
                    self.settings,
                    system_prompt=BASE_SYSTEM_PROMPT,
                    messages=chat_messages,
                    intent=decision.intent,
                    tool_results=tool_results,
                    tier=tier,
                ):
                    if ev["type"] == "delta":
                        await emit({"type": "llm.delta", "delta": ev["text"], "provider": provider})
                    elif ev["type"] == "done":
                        final_res = ev["result"]
                if final_res is not None:
                    return {
                        "text": final_res.text,
                        "provider": final_res.provider,
                        "model": final_res.model,
                        "tokens_in": final_res.tokens_in,
                        "tokens_out": final_res.tokens_out,
                        "cost_usd": final_res.cost_usd,
                    }
            except Exception as exc:
                last_error = f"{provider}: {exc}"
                await emit({"type": "llm.fallback", "failed_provider": provider, "error": str(exc)})

        raise RuntimeError(f"All providers failed: {last_error}")

    async def _run_council(
        self,
        *,
        session_id: str,
        decision: RoutingDecision,
        chat_messages: list[dict[str, str]],
        tool_results: list[dict[str, Any]],
        tier: str,
        emit: EventEmitter,
    ) -> dict[str, Any]:
        members = decision.council_providers
        await emit({"type": "council.start", "members": members})

        async def _collect_member(member_spec: str) -> dict[str, Any]:
            await emit({"type": "council.member_start", "member": member_spec})
            try:
                res = None
                async for ev in stream_provider(
                    member_spec,
                    self.settings,
                    system_prompt=BASE_SYSTEM_PROMPT,
                    messages=chat_messages,
                    intent=decision.intent,
                    tool_results=tool_results,
                    tier=tier,
                    max_tokens=500,
                ):
                    if ev["type"] == "delta":
                        await emit({"type": "council.member_delta", "member": member_spec, "delta": ev["text"]})
                    elif ev["type"] == "done":
                        res = ev["result"]
                await emit({"type": "council.member_done", "member": member_spec})
                return {
                    "member": member_spec,
                    "text": res.text if res else "",
                    "tokens_in": res.tokens_in if res else 0,
                    "tokens_out": res.tokens_out if res else 0,
                    "cost_usd": res.cost_usd if res else 0.0,
                }
            except Exception as exc:
                err_txt = f"Unavailable ({exc})"
                await emit({"type": "council.member_delta", "member": member_spec, "delta": err_txt})
                await emit({"type": "council.member_done", "member": member_spec})
                return {"member": member_spec, "text": err_txt, "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0}

        member_outputs = await asyncio.gather(*(_collect_member(m) for m in members))

        # Synthesis step
        synth_provider = decision.selected_provider
        synth_model = self.settings.model_for(synth_provider, tier="heavy")
        await emit({"type": "llm.start", "provider": f"council:{synth_provider}", "model": synth_model})

        opinions_block = "\n\n".join(
            f"### {mo['member']}\n{mo['text']}" for mo in member_outputs
        )
        synth_prompt = (
            f"Original Request: {decision.cleaned_prompt}\n\n"
            f"Council Member Perspectives:\n{opinions_block}\n\n"
            "Synthesize the strongest consensus answer, noting key agreements, trade-offs, and a clear recommendation."
        )

        synth_res = None
        async for ev in stream_provider(
            synth_provider,
            self.settings,
            system_prompt=BASE_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": synth_prompt}],
            intent=decision.intent,
            tool_results=tool_results,
            tier="heavy",
            max_tokens=900,
        ):
            if ev["type"] == "delta":
                await emit({"type": "llm.delta", "delta": ev["text"], "provider": f"council:{synth_provider}"})
            elif ev["type"] == "done":
                synth_res = ev["result"]

        total_in = sum(m["tokens_in"] for m in member_outputs) + (synth_res.tokens_in if synth_res else 0)
        total_out = sum(m["tokens_out"] for m in member_outputs) + (synth_res.tokens_out if synth_res else 0)
        total_cost = round(
            sum(m["cost_usd"] for m in member_outputs) + (synth_res.cost_usd if synth_res else 0.0), 6
        )

        return {
            "text": synth_res.text if synth_res else opinions_block,
            "provider": f"council:{synth_provider}",
            "model": synth_model,
            "tokens_in": total_in,
            "tokens_out": total_out,
            "cost_usd": total_cost,
            "council_members": [{"member": m["member"], "text": m["text"]} for m in member_outputs],
        }
