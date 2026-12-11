"""Configuration management for OmniAI (.env + runtime settings)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-sonnet-latest",
    "ollama": "llama3.2",
    "demo": "omniai-demo",
}

PROVIDER_ENV_KEYS: dict[str, str] = {
    "gemini": "GEMINI_API_KEY",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}


def load_dotenv(env_path: Path) -> dict[str, str]:
    """Parse a .env file into a dictionary without external dependencies."""
    values: dict[str, str] = {}
    if not env_path.is_file():
        return values
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1]
        values[key] = value
    return values


def _parse_bool(value: Any, default: bool = True) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return default


@dataclass
class Config:
    """Runtime configuration for OmniAI."""

    provider: str = ""
    model: str = ""
    gemini_api_key: str = ""
    gemini_model: str = DEFAULT_MODELS["gemini"]
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = DEFAULT_MODELS["openai"]
    anthropic_api_key: str = ""
    anthropic_model: str = DEFAULT_MODELS["anthropic"]
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = DEFAULT_MODELS["ollama"]
    workspace_dir: Path = field(default_factory=lambda: Path.cwd().resolve())
    data_dir: Path = field(default_factory=lambda: (Path.cwd() / ".omniai").resolve())
    plugins_dir: Path = field(default_factory=lambda: (Path(__file__).resolve().parent.parent / "plugins").resolve())
    max_steps: int = 15
    safe_mode: bool = True
    host: str = "127.0.0.1"
    port: int = 8080

    def __post_init__(self) -> None:
        self.workspace_dir = Path(self.workspace_dir).resolve()
        self.data_dir = Path(self.data_dir).resolve()
        self.plugins_dir = Path(self.plugins_dir).resolve()

    @property
    def db_path(self) -> Path:
        return self.data_dir / "omniai.db"

    @property
    def settings_path(self) -> Path:
        return self.data_dir / "settings.json"

    def resolve_provider(self) -> str:
        """Return configured provider or auto-detect from available credentials."""
        chosen = self.provider.strip().lower()
        if chosen in DEFAULT_MODELS:
            return chosen
        if self.gemini_api_key:
            return "gemini"
        if self.openai_api_key:
            return "openai"
        if self.anthropic_api_key:
            return "anthropic"
        return "demo"

    def resolve_model(self, provider: str | None = None) -> str:
        """Return the active model name for the given or resolved provider."""
        active = (provider or self.resolve_provider()).lower()
        if self.model.strip() and (not self.provider or self.provider.lower() == active):
            return self.model.strip()
        model_map = {
            "gemini": self.gemini_model,
            "openai": self.openai_model,
            "anthropic": self.anthropic_model,
            "ollama": self.ollama_model,
            "demo": DEFAULT_MODELS["demo"],
        }
        return model_map.get(active, DEFAULT_MODELS["demo"])

    def _apply_updates(self, updates: dict[str, Any]) -> dict[str, Any]:
        """Apply validated runtime setting updates in memory and return normalized dict."""
        applied: dict[str, Any] = {}
        allowed_fields = {
            "provider",
            "model",
            "gemini_api_key",
            "gemini_model",
            "openai_api_key",
            "openai_base_url",
            "openai_model",
            "anthropic_api_key",
            "anthropic_model",
            "ollama_base_url",
            "ollama_model",
            "max_steps",
            "safe_mode",
        }
        for key, value in updates.items():
            if key not in allowed_fields or value is None:
                continue
            if key == "safe_mode":
                parsed = _parse_bool(value, self.safe_mode)
                setattr(self, key, parsed)
                applied[key] = parsed
            elif key == "max_steps":
                parsed_int = max(1, min(50, int(value)))
                setattr(self, key, parsed_int)
                applied[key] = parsed_int
            else:
                text = str(value).strip()
                # Ignore masked key placeholders sent back by the Web UI
                if key.endswith("_api_key") and text.startswith("••••"):
                    continue
                setattr(self, key, text)
                applied[key] = text
        return applied

    def save_runtime_settings(self, updates: dict[str, Any]) -> None:
        """Persist user settings updates to .omniai/settings.json and apply in memory."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        existing: dict[str, Any] = {}
        if self.settings_path.is_file():
            try:
                existing = json.loads(self.settings_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                existing = {}
        existing.update(self._apply_updates(updates))
        self.settings_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")

    def to_public_dict(self) -> dict[str, Any]:
        """Return settings safe for UI display (API keys masked)."""
        active_provider = self.resolve_provider()
        return {
            "active_provider": active_provider,
            "active_model": self.resolve_model(active_provider),
            "provider": self.provider,
            "model": self.model,
            "gemini_model": self.gemini_model,
            "openai_base_url": self.openai_base_url,
            "openai_model": self.openai_model,
            "anthropic_model": self.anthropic_model,
            "ollama_base_url": self.ollama_base_url,
            "ollama_model": self.ollama_model,
            "workspace_dir": str(self.workspace_dir),
            "max_steps": self.max_steps,
            "safe_mode": self.safe_mode,
            "keys_configured": {
                "gemini": bool(self.gemini_api_key),
                "openai": bool(self.openai_api_key),
                "anthropic": bool(self.anthropic_api_key),
                "ollama": True,
            },
            "masked_keys": {
                "gemini_api_key": _mask_secret(self.gemini_api_key),
                "openai_api_key": _mask_secret(self.openai_api_key),
                "anthropic_api_key": _mask_secret(self.anthropic_api_key),
            },
        }

    @classmethod
    def load(cls, base_dir: Path | None = None) -> Config:
        """Load configuration from environment, .env, and saved runtime settings."""
        root = (base_dir or Path.cwd()).resolve()
        env_values = load_dotenv(root / ".env")
        # Also check repo root if invoked from elsewhere
        repo_root = Path(__file__).resolve().parent.parent
        if repo_root != root:
            repo_env = load_dotenv(repo_root / ".env")
            repo_env.update(env_values)
            env_values = repo_env

        def get_val(name: str, default: str = "") -> str:
            return os.environ.get(name, env_values.get(name, default)).strip()

        workspace_raw = get_val("OMNIAI_WORKSPACE", str(root))
        workspace_dir = Path(workspace_raw)
        if not workspace_dir.is_absolute():
            workspace_dir = (root / workspace_dir).resolve()
        else:
            workspace_dir = workspace_dir.resolve()

        data_raw = get_val("OMNIAI_DATA_DIR", ".omniai")
        data_dir = Path(data_raw)
        if not data_dir.is_absolute():
            data_dir = (workspace_dir / data_dir).resolve()
        else:
            data_dir = data_dir.resolve()

        plugins_dir = (repo_root / "plugins").resolve()
        cfg = cls(
            provider=get_val("OMNIAI_PROVIDER"),
            model=get_val("OMNIAI_MODEL"),
            gemini_api_key=get_val("GEMINI_API_KEY"),
            gemini_model=get_val("GEMINI_MODEL", DEFAULT_MODELS["gemini"]),
            openai_api_key=get_val("OPENAI_API_KEY"),
            openai_base_url=get_val("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            openai_model=get_val("OPENAI_MODEL", DEFAULT_MODELS["openai"]),
            anthropic_api_key=get_val("ANTHROPIC_API_KEY"),
            anthropic_model=get_val("ANTHROPIC_MODEL", DEFAULT_MODELS["anthropic"]),
            ollama_base_url=get_val("OLLAMA_BASE_URL", "http://localhost:11434"),
            ollama_model=get_val("OLLAMA_MODEL", DEFAULT_MODELS["ollama"]),
            workspace_dir=workspace_dir,
            data_dir=data_dir,
            plugins_dir=plugins_dir,
            max_steps=max(1, min(50, int(get_val("OMNIAI_MAX_STEPS", "15") or "15"))),
            safe_mode=_parse_bool(get_val("OMNIAI_SAFE_MODE", "true"), True),
            host=get_val("OMNIAI_HOST", "127.0.0.1"),
            port=int(get_val("OMNIAI_PORT", "8080") or "8080"),
        )

        if cfg.settings_path.is_file():
            try:
                saved = json.loads(cfg.settings_path.read_text(encoding="utf-8"))
                if isinstance(saved, dict):
                    cfg._apply_updates(saved)
            except (json.JSONDecodeError, OSError):
                pass

        return cfg


def _mask_secret(secret: str) -> str:
    if not secret:
        return ""
    if len(secret) <= 6:
        return "••••"
    return f"••••{secret[-4:]}"
