"""Configuration management for NEXUS."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv(env_path: Path) -> None:
    """Load simple KEY=VALUE lines from .env without overriding real environment variables."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


BASE_DIR = Path(__file__).resolve().parent.parent
_load_dotenv(BASE_DIR / ".env")


@dataclass
class Settings:
    """Runtime settings for NEXUS, supporting dynamic in-memory updates."""

    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip())
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip())
    anthropic_api_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", "").strip())
    ollama_base_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()
    )
    cost_mode: str = field(default_factory=lambda: os.getenv("NEXUS_COST_MODE", "balanced").strip().lower())
    whisper_mode: str = field(default_factory=lambda: os.getenv("NEXUS_WHISPER_MODE", "auto").strip().lower())
    whisper_model: str = field(default_factory=lambda: os.getenv("NEXUS_WHISPER_MODEL", "tiny").strip())
    host: str = field(default_factory=lambda: os.getenv("NEXUS_HOST", "127.0.0.1").strip())
    port: int = field(default_factory=lambda: int(os.getenv("NEXUS_PORT", "8000")))
    db_path: Path = field(default_factory=lambda: BASE_DIR / os.getenv("NEXUS_DB_PATH", "data/nexus.db"))
    workspace_root: Path = field(
        default_factory=lambda: (BASE_DIR / os.getenv("NEXUS_WORKSPACE_ROOT", ".")).resolve()
    )

    def available_providers(self, ollama_online: bool = False) -> list[str]:
        """Return currently usable LLM providers in priority order."""
        providers: list[str] = []
        if self.gemini_api_key:
            providers.append("gemini")
        if self.openai_api_key:
            providers.append("openai")
        if self.anthropic_api_key:
            providers.append("anthropic")
        if ollama_online:
            providers.append("ollama")
        providers.append("local-sandbox")
        return providers

    def model_for(self, provider: str, tier: str = "standard") -> str:
        """Select concrete model ID based on provider, cost mode, and task complexity tier."""
        mode = self.cost_mode if self.cost_mode in {"economy", "balanced", "performance"} else "balanced"
        use_heavy = (mode == "performance") or (mode == "balanced" and tier == "heavy")

        catalog = {
            "openai": ("gpt-4o", "gpt-4o-mini"),
            "gemini": ("gemini-2.5-pro", "gemini-2.5-flash"),
            "anthropic": ("claude-sonnet-4-5-20250929", "claude-haiku-4-5-20251001"),
            "ollama": ("llama3.1", "llama3.2"),
            "local-sandbox": ("nexus-reasoner-v1", "nexus-fast-v1"),
        }
        heavy_id, fast_id = catalog.get(provider, ("nexus-fast-v1", "nexus-fast-v1"))
        return heavy_id if use_heavy else fast_id
