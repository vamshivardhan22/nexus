"""Safe built-in tools and automatic intent-triggered tool dispatch for NEXUS."""

from __future__ import annotations

import ast
import math
import operator
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from .storage import NexusStore

SAFE_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

SAFE_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

SAFE_FUNCS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "ceil": math.ceil,
    "floor": math.floor,
    "pow": pow,
}

SAFE_CONSTS = {
    "pi": math.pi,
    "e": math.e,
}


def safe_eval_math(expression: str) -> float | int:
    """Safely evaluate an arithmetic/math expression using an AST whitelist."""
    clean = expression.strip().replace("^", "**").replace(",", "")
    if not clean or len(clean) > 200:
        raise ValueError("Expression must be 1-200 characters.")
    tree = ast.parse(clean, mode="eval")

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name) and node.id in SAFE_CONSTS:
            return SAFE_CONSTS[node.id]
        if isinstance(node, ast.UnaryOp) and type(node.op) in SAFE_UNARY_OPS:
            return SAFE_UNARY_OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in SAFE_BIN_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("Exponent out of safe bounds.")
            return SAFE_BIN_OPS[type(node.op)](left, right)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn_name = node.func.id
            if fn_name in SAFE_FUNCS and not node.keywords:
                args = [_eval(a) for a in node.args]
                return SAFE_FUNCS[fn_name](*args)
        raise ValueError(f"Unsupported expression element: {type(node).__name__}")

    result = _eval(tree)
    if isinstance(result, float) and result.is_integer():
        return int(result)
    return round(result, 8) if isinstance(result, float) else result


class ToolKit:
    """Registry of safe local tools executed during orchestration."""

    def __init__(self, store: NexusStore, workspace_root: Path) -> None:
        self.store = store
        self.workspace_root = workspace_root.resolve()

    def _resolve_safe_path(self, rel_path: str) -> Path:
        candidate = (self.workspace_root / (rel_path or ".")).resolve()
        if not candidate.is_relative_to(self.workspace_root):
            raise PermissionError("Access denied: path escapes workspace sandbox.")
        return candidate

    async def execute(self, tool_name: str, args: dict[str, Any], session_id: str = "") -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            output, summary = await self._dispatch(tool_name, args, session_id)
            ok = True
        except Exception as exc:
            output = {"error": str(exc)}
            summary = f"Error: {exc}"
            ok = False
        elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "tool": tool_name,
            "args": args,
            "ok": ok,
            "output": output,
            "summary": summary,
            "duration_ms": elapsed,
        }

    async def _dispatch(
        self, tool_name: str, args: dict[str, Any], session_id: str
    ) -> tuple[Any, str]:
        if tool_name == "calculate":
            expr = str(args.get("expression", ""))
            val = safe_eval_math(expr)
            return {"expression": expr, "result": val}, f"`{expr}` = **{val}**"

        if tool_name == "current_datetime":
            now_local = datetime.now().astimezone()
            now_utc = datetime.now(timezone.utc)
            info = {
                "local_iso": now_local.isoformat(timespec="seconds"),
                "utc_iso": now_utc.isoformat(timespec="seconds"),
                "weekday": now_local.strftime("%A"),
            }
            return info, f"{info['weekday']} {info['local_iso']}"

        if tool_name == "save_note":
            note = self.store.save_note(
                title=str(args.get("title", "Quick Note")),
                content=str(args.get("content", "")),
                tags=list(args.get("tags", [])),
                source_session=session_id,
            )
            return note, f"Saved memory note **{note['title']}** (`{note['id']}`)"

        if tool_name == "search_notes":
            query = str(args.get("query", ""))
            notes = self.store.search_notes(query=query, limit=5)
            titles = ", ".join(n["title"] for n in notes) if notes else "no matches"
            return notes, f"Found {len(notes)} note(s): {titles}"

        if tool_name == "create_task":
            task = self.store.create_task(
                title=str(args.get("title", "")),
                priority=str(args.get("priority", "medium")),
                source_session=session_id,
            )
            return task, f"Created {task['priority']}-priority task: **{task['title']}**"

        if tool_name == "list_tasks":
            tasks = self.store.list_tasks(status=args.get("status"), limit=15)
            open_cnt = sum(1 for t in tasks if t["status"] == "open")
            return tasks, f"{len(tasks)} task(s) retrieved ({open_cnt} open)"

        if tool_name == "complete_task":
            task_id = str(args.get("task_id", ""))
            updated = self.store.update_task_status(task_id, "done")
            if not updated:
                raise ValueError(f"Task '{task_id}' not found.")
            return updated, f"Marked task **{updated['title']}** as done"

        if tool_name == "workspace_list":
            target = self._resolve_safe_path(str(args.get("path", ".")))
            if not target.exists():
                raise FileNotFoundError(f"Path not found: {args.get('path', '.')}")
            entries = sorted(
                [
                    {
                        "name": p.name,
                        "type": "dir" if p.is_dir() else "file",
                        "size": p.stat().st_size if p.is_file() else 0,
                    }
                    for p in target.iterdir()
                    if not p.name.startswith(".") and p.name != "__pycache__"
                ],
                key=lambda x: (x["type"] != "dir", x["name"].lower()),
            )[:35]
            return entries, f"Listed {len(entries)} item(s) in `{args.get('path', '.')}`"

        if tool_name == "workspace_read":
            rel = str(args.get("path", ""))
            target = self._resolve_safe_path(rel)
            if not target.is_file():
                raise FileNotFoundError(f"File not found: {rel}")
            text = target.read_text(encoding="utf-8", errors="replace")
            clipped = text[:3000]
            return {"path": rel, "preview": clipped, "chars": len(text)}, f"Read `{rel}` ({len(text)} chars)"

        if tool_name == "web_lookup":
            query = str(args.get("query", "")).strip()
            if not query:
                raise ValueError("Empty query")
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(
                    "https://api.duckduckgo.com/",
                    params={"q": query, "format": "json", "no_html": "1", "skip_disambig": "1"},
                )
                data = resp.json()
                abstract = (data.get("AbstractText") or "").strip()
                heading = (data.get("Heading") or query).strip()
                related = [
                    r.get("Text", "")
                    for r in (data.get("RelatedTopics") or [])[:3]
                    if isinstance(r, dict) and r.get("Text")
                ]
                if not abstract and related:
                    abstract = " | ".join(related)
                if not abstract:
                    abstract = "No instant summary returned; use LLM synthesis or refine query."
                return {"heading": heading, "summary": abstract, "related": related}, f"Lookup `{heading}`: {abstract[:120]}"

        raise ValueError(f"Unknown tool: {tool_name}")


def plan_automatic_tools(prompt: str, intent: str, input_mode: str) -> list[tuple[str, dict[str, Any]]]:
    """Infer high-confidence local tools to run automatically before/alongside LLM generation."""
    planned: list[tuple[str, dict[str, Any]]] = []
    text = prompt.strip()
    lower = text.lower()

    # 1. Explicit arithmetic expressions
    expr_match = re.search(
        r"(?:calculate|compute|what is|eval|solve)?\s*([0-9\(\)\.\s\+\-\*/\^%,]{3,80})",
        text,
        re.IGNORECASE,
    )
    if intent == "math_analysis" and expr_match:
        candidate = expr_match.group(1).strip().rstrip("?.!")
        if re.search(r"\d\s*[\+\-\*/\^%]\s*\d", candidate):
            planned.append(("calculate", {"expression": candidate}))

    # 2. Memory save cues
    rem_match = re.match(
        r"^(?:remember(?:\s+that)?|save(?:\s+a)?\s+note(?:\s+that)?|note(?:\s+that)?)\s*[:\-]?\s*(.+)$",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if rem_match:
        body = rem_match.group(1).strip()
        title = " ".join(body.split()[:6]).rstrip(".,;:")
        planned.append(("save_note", {"title": title, "content": body, "tags": [input_mode, "memory"]}))

    # 3. Task creation cues
    task_match = re.match(
        r"^(?:add\s+(?:a\s+)?task|create\s+(?:a\s+)?task|todo|remind\s+me\s+to|i\s+need\s+to)\s*[:\-]?\s*(.+)$",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if task_match:
        task_title = task_match.group(1).strip().rstrip(".")
        prio = "high" if any(w in lower for w in ("urgent", "asap", "critical", "today")) else "medium"
        planned.append(("create_task", {"title": task_title[:160], "priority": prio}))

    # 4. Voice memo multi-sentence action extraction
    if intent == "voice_memo" and not task_match:
        planned.append(("save_note", {"title": "Voice Memo: " + " ".join(text.split()[:5]), "content": text, "tags": ["voice-memo"]}))
        for sentence in re.split(r"[.!?\n]+", text):
            s = sentence.strip()
            if re.search(r"\b(need to|must|should|remember to|don't forget to|todo)\b", s, re.IGNORECASE):
                planned.append(("create_task", {"title": s[:140], "priority": "medium"}))
                break

    # 5. Memory recall / task list cues
    if any(k in lower for k in ("my tasks", "list tasks", "what tasks", "todo list", "open tasks")):
        planned.append(("list_tasks", {"status": "open"}))
    if any(k in lower for k in ("recall", "my notes", "what did i note", "search notes", "search memory")):
        q = re.sub(r"\b(recall|my notes|what did i note|search notes|search memory|about|on|for)\b", "", lower).strip()
        planned.append(("search_notes", {"query": q}))

    # 6. Workspace inspection cues
    if intent == "code_engineering" and any(k in lower for k in ("files", "workspace", "directory", "folder", "project structure")):
        planned.append(("workspace_list", {"path": "."}))

    # 7. Time/date cues
    if any(k in lower for k in ("what time", "current time", "today's date", "what date", "what day is")):
        planned.append(("current_datetime", {}))

    # 8. Web lookup for research queries if explicit search requested
    if intent == "research_synthesis" and any(k in lower for k in ("search ", "look up", "lookup", "what is ")):
        q = re.sub(r"^(?:search|look up|lookup|what is)\s+", "", text, flags=re.IGNORECASE).strip("?. ")
        if q:
            planned.append(("web_lookup", {"query": q}))

    return planned[:4]
