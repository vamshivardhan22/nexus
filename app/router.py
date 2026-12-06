"""Transparent Intent Routing Engine for NEXUS."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence

from .config import Settings

INTENT_RULES: dict[str, dict[str, object]] = {
    "code_engineering": {
        "keywords": [
            "code", "python", "javascript", "typescript", "fastapi", "websocket", "sql",
            "bug", "debug", "refactor", "function", "class", "api", "endpoint", "test",
            "pytest", "git", "docker", "regex", "algorithm", "architecture", "error", "traceback",
        ],
        "preferred_providers": ["anthropic", "openai", "gemini", "ollama", "local-sandbox"],
        "tier": "heavy",
        "tools": ["workspace_list", "workspace_read"],
        "description": "Software engineering, debugging, or system architecture",
    },
    "math_analysis": {
        "keywords": [
            "calculate", "compute", "budget", "cost", "pricing", "sum", "average", "percentage",
            "roi", "latency", "throughput", "math", "equation", "forecast", "estimate", "tokens per",
        ],
        "preferred_providers": ["openai", "gemini", "anthropic", "ollama", "local-sandbox"],
        "tier": "standard",
        "tools": ["calculate"],
        "description": "Quantitative calculation, budgeting, or numeric analysis",
    },
    "task_memory_ops": {
        "keywords": [
            "remember", "note", "save note", "recall", "what did i", "my notes", "todo",
            "to-do", "task", "remind", "action item", "checklist", "add task", "list tasks",
            "complete task", "done with",
        ],
        "preferred_providers": ["gemini", "openai", "anthropic", "ollama", "local-sandbox"],
        "tier": "standard",
        "tools": ["save_note", "search_notes", "create_task", "list_tasks", "complete_task"],
        "description": "Personal memory capture, knowledge recall, or task management",
    },
    "research_synthesis": {
        "keywords": [
            "compare", "versus", "vs", "research", "explain", "summarize", "pros and cons",
            "tradeoff", "latest", "search", "wikipedia", "what is", "how does", "overview",
            "analyze", "deep dive",
        ],
        "preferred_providers": ["gemini", "openai", "anthropic", "ollama", "local-sandbox"],
        "tier": "heavy",
        "tools": ["web_lookup", "search_notes"],
        "description": "Research, comparison, synthesis, or knowledge lookup",
    },
    "voice_memo": {
        "keywords": [
            "voice memo", "brain dump", "meeting notes", "ramble", "transcribe",
            "action items from", "structure this thought",
        ],
        "preferred_providers": ["gemini", "anthropic", "openai", "ollama", "local-sandbox"],
        "tier": "standard",
        "tools": ["save_note", "create_task"],
        "description": "Voice-memo structuring into notes and actionable tasks",
    },
    "general_chat": {
        "keywords": [],
        "preferred_providers": ["gemini", "openai", "anthropic", "ollama", "local-sandbox"],
        "tier": "standard",
        "tools": ["current_datetime", "search_notes"],
        "description": "General conversational assistance",
    },
}

PROVIDER_ALIASES = {
    "openai": "openai",
    "chatgpt": "openai",
    "gpt": "openai",
    "gemini": "gemini",
    "google": "gemini",
    "anthropic": "anthropic",
    "claude": "anthropic",
    "ollama": "ollama",
    "local": "local-sandbox",
    "sandbox": "local-sandbox",
}


@dataclass
class RoutingDecision:
    intent: str
    confidence: float
    selected_provider: str
    selected_model: str
    reason: str
    suggested_tools: list[str] = field(default_factory=list)
    fallback_chain: list[str] = field(default_factory=list)
    council_mode: bool = False
    council_providers: list[str] = field(default_factory=list)
    cleaned_prompt: str = ""


class IntentRouter:
    """Routes user prompts (text or Whisper transcripts) to the optimal model and toolset."""

    def route(
        self,
        prompt: str,
        settings: Settings,
        *,
        available_providers: Sequence[str],
        input_mode: str = "text",
        forced_provider: str | None = None,
        council_mode: bool = False,
    ) -> RoutingDecision:
        cleaned = prompt.strip()
        lower = cleaned.lower()

        # Parse inline overrides like /council, /code, @claude, @gemini, @openai
        if lower.startswith("/council"):
            council_mode = True
            cleaned = cleaned[len("/council"):].strip() or prompt
            lower = cleaned.lower()

        inline_provider: str | None = None
        mention_match = re.match(r"^@([a-zA-Z0-9_-]+)\s+(.*)$", cleaned, re.DOTALL)
        if mention_match:
            alias = mention_match.group(1).lower()
            if alias in PROVIDER_ALIASES:
                inline_provider = PROVIDER_ALIASES[alias]
                cleaned = mention_match.group(2).strip()
                lower = cleaned.lower()

        # Score intents
        scores: dict[str, int] = {}
        matched_terms: dict[str, list[str]] = {}
        for intent_name, cfg in INTENT_RULES.items():
            hits: list[str] = []
            for kw in cfg["keywords"]:  # type: ignore[index]
                if " " in kw:
                    if kw in lower:
                        hits.append(kw)
                else:
                    if re.search(rf"\b{re.escape(kw)}\b", lower):
                        hits.append(kw)
            scores[intent_name] = len(hits)
            matched_terms[intent_name] = hits

        # Math expression heuristic (e.g., "245 * 18" or "(1200 + 450) / 12")
        if re.search(r"\d+\s*[\+\-\*/\^]\s*\d+", lower):
            scores["math_analysis"] = scores.get("math_analysis", 0) + 2
            matched_terms.setdefault("math_analysis", []).append("arithmetic_expr")

        # Voice-memo heuristic: long spoken input with task/remember cues
        if input_mode == "voice" and len(cleaned.split()) >= 18 and scores.get("task_memory_ops", 0) > 0:
            scores["voice_memo"] = scores.get("voice_memo", 0) + 3
            matched_terms.setdefault("voice_memo", []).append("spoken_action_capture")

        # Select winning intent
        best_intent = "general_chat"
        best_score = 0
        for intent_name, sc in scores.items():
            if sc > best_score:
                best_score = sc
                best_intent = intent_name

        # Slash command force-intent
        for slash, intent_target in [
            ("/code", "code_engineering"),
            ("/research", "research_synthesis"),
            ("/math", "math_analysis"),
            ("/note", "task_memory_ops"),
            ("/task", "task_memory_ops"),
            ("/memo", "voice_memo"),
        ]:
            if lower.startswith(slash + " ") or lower == slash:
                best_intent = intent_target
                best_score = max(best_score, 4)
                cleaned = cleaned[len(slash):].strip() or cleaned
                break

        confidence = min(0.98, round(0.62 + best_score * 0.11, 2)) if best_score > 0 else 0.72
        rule = INTENT_RULES[best_intent]
        tier = str(rule["tier"])
        suggested_tools = list(rule["tools"])  # type: ignore[arg-type]

        # Determine fallback chain respecting availability
        avail_set = list(available_providers) or ["local-sandbox"]
        preferred_order = list(rule["preferred_providers"])  # type: ignore[arg-type]
        chain = [p for p in preferred_order if p in avail_set]
        for p in avail_set:
            if p not in chain:
                chain.append(p)

        explicit = inline_provider or (PROVIDER_ALIASES.get(forced_provider.lower()) if forced_provider else None)
        if explicit and explicit in avail_set:
            selected_provider = explicit
            chain = [explicit] + [p for p in chain if p != explicit]
            reason = f"Explicitly pinned to {explicit}; intent={best_intent}"
        else:
            selected_provider = chain[0]
            terms = matched_terms.get(best_intent, [])
            if terms:
                reason = f"Matched {best_intent} cues ({', '.join(terms[:3])}); best available={selected_provider}"
            else:
                reason = f"Defaulted to {best_intent}; routed to fastest available={selected_provider}"

        selected_model = settings.model_for(selected_provider, tier=tier)

        council_providers: list[str] = []
        if council_mode:
            real_providers = [p for p in avail_set if p != "local-sandbox"]
            if len(real_providers) >= 2:
                council_providers = real_providers[:3]
            else:
                # In single-key or sandbox setups, run 3 specialist council perspectives!
                base = real_providers[0] if real_providers else "local-sandbox"
                council_providers = [f"{base}:architect", f"{base}:pragmatist", f"{base}:critic"]

        return RoutingDecision(
            intent=best_intent,
            confidence=confidence,
            selected_provider=selected_provider,
            selected_model=selected_model,
            reason=reason,
            suggested_tools=suggested_tools,
            fallback_chain=chain,
            council_mode=council_mode,
            council_providers=council_providers,
            cleaned_prompt=cleaned,
        )
