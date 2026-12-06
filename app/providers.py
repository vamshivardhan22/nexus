"""Async streaming LLM provider adapters with cost estimation and Local Sandbox fallback."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any, AsyncIterator

import httpx

from .config import Settings

# Approximate pricing per 1M tokens (input_usd, output_usd)
MODEL_PRICING: dict[str, tuple[float, float]] = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.15, 0.60),
    "claude-sonnet-4-5-20250929": (3.00, 15.00),
    "claude-haiku-4-5-20251001": (0.80, 4.00),
}


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4) if text else 0


def estimate_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    in_rate, out_rate = MODEL_PRICING.get(model, (0.0, 0.0))
    return round((tokens_in * in_rate + tokens_out * out_rate) / 1_000_000.0, 6)


@dataclass
class StreamResult:
    provider: str
    model: str
    text: str
    tokens_in: int
    tokens_out: int
    cost_usd: float


async def check_ollama_online(base_url: str) -> bool:
    if not base_url:
        return False
    try:
        is_local = "127.0.0.1" in base_url or "localhost" in base_url
        async with httpx.AsyncClient(timeout=1.5, trust_env=not is_local) as client:
            resp = await client.get(f"{base_url.rstrip('/')}/api/tags")
            return resp.status_code == 200
    except Exception:
        return False


async def _stream_openai(
    api_key: str,
    model: str,
    system_prompt: str,
    messages: list[dict[str, str]],
    max_tokens: int,
) -> AsyncIterator[dict[str, Any]]:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(api_key=api_key)
    payload = [{"role": "system", "content": system_prompt}, *messages]
    stream = await client.chat.completions.create(
        model=model,
        messages=payload,  # type: ignore[arg-type]
        max_tokens=max_tokens,
        temperature=0.35,
        stream=True,
    )
    full: list[str] = []
    async for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            full.append(delta)
            yield {"type": "delta", "text": delta}
    text = "".join(full)
    t_in = estimate_tokens(system_prompt + " ".join(m["content"] for m in messages))
    t_out = estimate_tokens(text)
    yield {
        "type": "done",
        "result": StreamResult("openai", model, text, t_in, t_out, estimate_cost(model, t_in, t_out)),
    }


async def _stream_anthropic(
    api_key: str,
    model: str,
    system_prompt: str,
    messages: list[dict[str, str]],
    max_tokens: int,
) -> AsyncIterator[dict[str, Any]]:
    from anthropic import AsyncAnthropic

    client = AsyncAnthropic(api_key=api_key)
    full: list[str] = []
    t_in = 0
    t_out = 0
    async with client.messages.stream(
        model=model,
        system=system_prompt,
        messages=messages,  # type: ignore[arg-type]
        max_tokens=max_tokens,
        temperature=0.35,
    ) as stream:
        async for text_delta in stream.text_stream:
            if text_delta:
                full.append(text_delta)
                yield {"type": "delta", "text": text_delta}
        final_msg = await stream.get_final_message()
        if getattr(final_msg, "usage", None):
            t_in = int(final_msg.usage.input_tokens or 0)
            t_out = int(final_msg.usage.output_tokens or 0)

    text = "".join(full)
    if not t_out:
        t_in = estimate_tokens(system_prompt + " ".join(m["content"] for m in messages))
        t_out = estimate_tokens(text)
    yield {
        "type": "done",
        "result": StreamResult("anthropic", model, text, t_in, t_out, estimate_cost(model, t_in, t_out)),
    }


async def _stream_gemini(
    api_key: str,
    model: str,
    system_prompt: str,
    messages: list[str] | list[dict[str, str]],
    max_tokens: int,
) -> AsyncIterator[dict[str, Any]]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent?alt=sse"
    contents = [
        {
            "role": "model" if m["role"] == "assistant" else "user",  # type: ignore[index]
            "parts": [{"text": m["content"]}],  # type: ignore[index]
        }
        for m in messages
    ]
    payload: dict[str, Any] = {
        "contents": contents,
        "generationConfig": {"maxOutputTokens": max_tokens, "temperature": 0.35},
    }
    if system_prompt:
        payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}

    full: list[str] = []
    t_in = 0
    t_out = 0
    async with httpx.AsyncClient(timeout=60.0) as client:
        async with client.stream(
            "POST",
            url,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            json=payload,
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                raw = line[6:].strip()
                if not raw or raw == "[DONE]":
                    continue
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                candidates = data.get("candidates") or []
                parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
                for p in parts:
                    chunk_text = p.get("text", "")
                    if chunk_text:
                        full.append(chunk_text)
                        yield {"type": "delta", "text": chunk_text}
                usage = data.get("usageMetadata") or {}
                if usage:
                    t_in = int(usage.get("promptTokenCount", t_in))
                    t_out = int(usage.get("candidatesTokenCount", t_out))

    text = "".join(full)
    if not t_out:
        t_in = estimate_tokens(system_prompt)
        t_out = estimate_tokens(text)
    yield {
        "type": "done",
        "result": StreamResult("gemini", model, text, t_in, t_out, estimate_cost(model, t_in, t_out)),
    }


async def _stream_ollama(
    base_url: str,
    model: str,
    system_prompt: str,
    messages: list[dict[str, str]],
) -> AsyncIterator[dict[str, Any]]:
    url = f"{base_url.rstrip('/')}/api/chat"
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system_prompt}, *messages],
        "stream": True,
    }
    full: list[str] = []
    async with httpx.AsyncClient(timeout=90.0) as client:
        async with client.stream("POST", url, json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.strip():
                    continue
                data = json.loads(line)
                delta = (data.get("message") or {}).get("content", "")
                if delta:
                    full.append(delta)
                    yield {"type": "delta", "text": delta}

    text = "".join(full)
    t_in = estimate_tokens(system_prompt + " ".join(m["content"] for m in messages))
    t_out = estimate_tokens(text)
    yield {
        "type": "done",
        "result": StreamResult("ollama", model, text, t_in, t_out, 0.0),
    }


async def _stream_local_sandbox(
    model: str,
    prompt: str,
    intent: str,
    tool_results: list[dict[str, Any]],
    persona_role: str = "",
) -> AsyncIterator[dict[str, Any]]:
    """Deterministic, tool-grounded local sandbox responder for zero-key operation."""
    lines: list[str] = []

    if persona_role:
        lines.append(f"**[{persona_role.title()} Perspective]**\n")

    if tool_results:
        lines.append("### Tool Findings\n")
        for tr in tool_results:
            name = tr.get("tool", "tool")
            summary = tr.get("summary") or str(tr.get("output", ""))
            lines.append(f"- **`{name}`**: {summary}")
        lines.append("")

    if intent == "code_engineering":
        if persona_role == "architect":
            lines.append(
                "Focus on clean boundaries: separate transport (WebSocket/REST) from routing and "
                "provider streaming adapters so any LLM backend can be swapped without touching UI state."
            )
        elif persona_role == "critic":
            lines.append(
                "Watch for edge cases: validate WebSocket disconnects, enforce path sandboxing for "
                "file tools, and bound audio upload sizes before passing to Whisper."
            )
        else:
            lines.append(
                f"### Orchestration Summary (`{intent}`)\n"
                f"Analyzed request: *\"{prompt[:160]}\"*.\n\n"
                "- **Pipeline**: Intent routed to engineering tier with workspace inspection tools.\n"
                "- **Tip**: Add `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, or `GEMINI_API_KEY` in Settings "
                "(or `.env`) to unlock full live cloud synthesis on top of these tool results."
            )
    elif intent == "math_analysis":
        lines.append(
            "### Quantitative Result\n"
            "Exact arithmetic was evaluated locally via NEXUS's AST-safe math engine (no floating guesswork)."
        )
    elif intent in {"task_memory_ops", "voice_memo"}:
        lines.append(
            "### Personal OS Update\n"
            "Your request was processed directly against your persistent SQLite FTS5 memory & task store. "
            "Check the **Tasks** and **Memory** tabs on the right panel to inspect or manage items."
        )
    elif intent == "research_synthesis":
        lines.append(
            f"### Research Synthesis\n"
            f"Collected available local memory and live lookup context for: *\"{prompt[:160]}\"*.\n"
            "Configure a Gemini, OpenAI, or Anthropic API key in Settings for deep multi-source prose synthesis."
        )
    else:
        if persona_role:
            lines.append(
                f"From the **{persona_role}** angle on *\"{prompt[:120]}\"*: prioritize clarity, "
                "verifiable outputs, and incremental execution with observable telemetry."
            )
        else:
            lines.append(
                f"### NEXUS Local Sandbox Response\n"
                f"Processed *\"{prompt[:160]}\"* under intent **`{intent}`**.\n\n"
                "Everything—Whisper speech transcription, intent routing, safe tool execution, "
                "SQLite FTS5 memory, and real-time WebSocket streaming—is running live. "
                "Add any LLM API key in the **Settings** drawer to upgrade generation to GPT-4o, Gemini, or Claude."
            )

    full_text = "\n".join(lines).strip()
    words = full_text.split(" ")
    for idx, word in enumerate(words):
        chunk = word if idx == 0 else " " + word
        yield {"type": "delta", "text": chunk}
        await asyncio.sleep(0.012)

    t_in = estimate_tokens(prompt)
    t_out = estimate_tokens(full_text)
    yield {
        "type": "done",
        "result": StreamResult("local-sandbox", model, full_text, t_in, t_out, 0.0),
    }


async def stream_provider(
    provider_spec: str,
    settings: Settings,
    *,
    system_prompt: str,
    messages: list[dict[str, str]],
    intent: str,
    tool_results: list[dict[str, Any]],
    tier: str = "standard",
    max_tokens: int = 1200,
) -> AsyncIterator[dict[str, Any]]:
    """Stream tokens from a provider (supports 'provider:role' specs for Council mode)."""
    if ":" in provider_spec:
        provider, role = provider_spec.split(":", 1)
    else:
        provider, role = provider_spec, ""

    model = settings.model_for(provider, tier=tier)
    role_system = system_prompt
    if role:
        role_system += (
            f"\n\nCOUNCIL ROLE: You are the **{role.upper()}** member of the NEXUS AI Council. "
            "Give a concise, high-signal 3-5 bullet perspective from your specific lens."
        )

    latest_user = messages[-1]["content"] if messages else ""

    if provider == "openai" and settings.openai_api_key:
        async for ev in _stream_openai(settings.openai_api_key, model, role_system, messages, max_tokens):
            yield ev
        return

    if provider == "anthropic" and settings.anthropic_api_key:
        async for ev in _stream_anthropic(settings.anthropic_api_key, model, role_system, messages, max_tokens):
            yield ev
        return

    if provider == "gemini" and settings.gemini_api_key:
        async for ev in _stream_gemini(settings.gemini_api_key, model, role_system, messages, max_tokens):
            yield ev
        return

    if provider == "ollama":
        async for ev in _stream_ollama(settings.ollama_base_url, model, role_system, messages):
            yield ev
        return

    async for ev in _stream_local_sandbox(
        model, latest_user, intent, tool_results, persona_role=role
    ):
        yield ev
