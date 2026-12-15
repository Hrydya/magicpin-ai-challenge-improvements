"""Lightweight stdlib HTTP LLM client (temperature=0, env-var API keys only)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Protocol
from urllib import request as urlrequest

DEFAULT_MODELS: dict[str, str] = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-sonnet-20241022",
    "gemini": "gemini-2.5-flash",
    "deepseek": "deepseek-chat",
    "groq": "llama-3.1-70b-versatile",
    "openrouter": "openai/gpt-4o-mini",
    "ollama": "llama3",
}

PROVIDER_KEY_ENVS: dict[str, tuple[str, ...]] = {
    "openai": ("VERA_LLM_API_KEY", "OPENAI_API_KEY"),
    "anthropic": ("VERA_LLM_API_KEY", "ANTHROPIC_API_KEY"),
    "gemini": ("VERA_LLM_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "deepseek": ("VERA_LLM_API_KEY", "DEEPSEEK_API_KEY"),
    "groq": ("VERA_LLM_API_KEY", "GROQ_API_KEY"),
    "openrouter": ("VERA_LLM_API_KEY", "OPENROUTER_API_KEY"),
    "ollama": (),
}


class LLMClient(Protocol):
    """Protocol for LLM phrasing clients."""

    def complete(self, system: str, prompt: str, timeout: float = 8.0) -> str:
        """Return model completion string."""


@dataclass(frozen=True)
class EnvLLMConfig:
    """Configuration resolved strictly from environment variables."""

    provider: str
    api_key: str
    model: str
    timeout_seconds: float
    ollama_url: str


def load_llm_config_from_env() -> EnvLLMConfig | None:
    """Resolve LLM settings from env vars. Returns None when no key is configured."""
    if os.getenv("VERA_LLM_DISABLED", "").strip().lower() in {"1", "true", "yes"}:
        return None

    provider = os.getenv("VERA_LLM_PROVIDER", "openai").strip().lower()
    if provider not in DEFAULT_MODELS:
        return None

    api_key = ""
    for env_name in PROVIDER_KEY_ENVS.get(provider, ()):
        val = os.getenv(env_name, "").strip()
        if val:
            api_key = val
            break

    if provider != "ollama" and not api_key:
        return None
    if provider == "ollama" and not os.getenv("VERA_USE_OLLAMA", "").strip():
        return None

    model = os.getenv("VERA_LLM_MODEL", "").strip() or DEFAULT_MODELS[provider]
    try:
        timeout = float(os.getenv("VERA_LLM_TIMEOUT", "22.0"))
    except ValueError:
        timeout = 8.0
    ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")

    return EnvLLMConfig(
        provider=provider,
        api_key=api_key,
        model=model,
        timeout_seconds=max(0.5, min(timeout, 25.0)),
        ollama_url=ollama_url,
    )


class StdlibLLMClient:
    """Zero-dependency HTTP LLM client enforcing temperature=0."""

    def __init__(self, config: EnvLLMConfig) -> None:
        self.config = config

    def complete(self, system: str, prompt: str, timeout: float | None = None) -> str:
        t = timeout if timeout is not None else self.config.timeout_seconds
        provider = self.config.provider

        if provider in {"openai", "deepseek", "groq", "openrouter"}:
            endpoint_map = {
                "openai": "https://api.openai.com/v1/chat/completions",
                "deepseek": "https://api.deepseek.com/v1/chat/completions",
                "groq": "https://api.groq.com/openai/v1/chat/completions",
                "openrouter": "https://openrouter.ai/api/v1/chat/completions",
            }
            payload = {
                "model": self.config.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0,
                "max_tokens": 350,
            }
            headers = {
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
            }
            req = urlrequest.Request(
                endpoint_map[provider],
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
            )
            with urlrequest.urlopen(req, timeout=t) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return str(data["choices"][0]["message"]["content"]).strip()

        if provider == "anthropic":
            payload = {
                "model": self.config.model,
                "system": system,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "max_tokens": 350,
            }
            headers = {
                "x-api-key": self.config.api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            }
            req = urlrequest.Request(
                "https://api.anthropic.com/v1/messages",
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
            )
            with urlrequest.urlopen(req, timeout=t) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return str(data["content"][0]["text"]).strip()

        if provider == "gemini":
            payload = {
                "contents": [{"parts": [{"text": f"{system}\n\n{prompt}"}]}],
                "generationConfig": {"temperature": 0, "maxOutputTokens": 350},
            }
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{self.config.model}:generateContent?key={self.config.api_key}"
            )
            req = urlrequest.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urlrequest.urlopen(req, timeout=t) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return str(data["candidates"][0]["content"]["parts"][0]["text"]).strip()

        if provider == "ollama":
            payload = {
                "model": self.config.model,
                "prompt": f"{system}\n\n{prompt}",
                "stream": False,
                "options": {"temperature": 0},
            }
            req = urlrequest.Request(
                f"{self.config.ollama_url}/api/generate",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urlrequest.urlopen(req, timeout=t) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return str(data["response"]).strip()

        raise ValueError(f"Unsupported provider: {provider}")


def get_default_llm_client() -> StdlibLLMClient | None:
    """Create an LLM client from env vars if configured; otherwise return None."""
    cfg = load_llm_config_from_env()
    if cfg is None:
        return None
    return StdlibLLMClient(cfg)
