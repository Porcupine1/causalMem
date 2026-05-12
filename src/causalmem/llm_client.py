"""Small LLM client abstraction with JSONL caching."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, Optional


DEFAULT_OPENAI_MODEL = "gpt-5.4-nano"
OPENAI_CHAT_MODELS = [
    {
        "id": "gpt-5.4-nano",
        "label": "gpt-5.4-nano - cheapest",
    },
    {
        "id": "gpt-5.4-mini",
        "label": "gpt-5.4-mini - balanced",
    },
    {
        "id": "gpt-5.4",
        "label": "gpt-5.4 - most capable",
    },
]


class LLMUnavailable(RuntimeError):
    """Raised when no configured LLM backend can be used."""


class CachedOpenAIClient:
    """OpenAI Chat Completions wrapper with deterministic request caching."""

    def __init__(
        self,
        model: str = DEFAULT_OPENAI_MODEL,
        cache_path: str | Path = ".cache/causalmem/openai_cache.jsonl",
        temperature: float = 0.0,
        api_key: Optional[str] = None,
    ) -> None:
        self.model = model
        self.cache_path = Path(cache_path)
        self.temperature = temperature
        self.api_key = api_key or os.getenv("OPENAI_API_KEY") or _dotenv_value("OPENAI_API_KEY")
        self._cache: Dict[str, str] = {}
        self._client: Any = None
        self._lock = threading.RLock()
        self._load_cache()

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        cache_key = self._cache_key(system_prompt, user_prompt)
        with self._lock:
            if cache_key in self._cache:
                return self._cache[cache_key]

        if not self.api_key:
            raise LLMUnavailable("OPENAI_API_KEY is not set.")

        client = self._openai_client()
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
        )
        text = response.choices[0].message.content or ""
        self._write_cache(cache_key, text)
        return text

    def _openai_client(self) -> Any:
        with self._lock:
            if self._client is not None:
                return self._client
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise LLMUnavailable(
                    "The openai package is not installed. Install with `pip install -e .[openai]`."
                ) from exc
            self._client = OpenAI(api_key=self.api_key)
            return self._client

    def _cache_key(self, system_prompt: str, user_prompt: str) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "temperature": self.temperature,
                "system": system_prompt,
                "user": user_prompt,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _load_cache(self) -> None:
        if not self.cache_path.exists():
            return
        for line in self.cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = item.get("key")
            value = item.get("value")
            if isinstance(key, str) and isinstance(value, str):
                self._cache[key] = value

    def _write_cache(self, key: str, value: str) -> None:
        with self._lock:
            self._cache[key] = value
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "value": value}) + "\n")


class AMAQueryClientAdapter:
    """Adapter for AMA-Bench clients that expose `query(prompt, ...)`."""

    def __init__(self, client: Any, temperature: float = 0.0, max_tokens: int = 4096) -> None:
        self.client = client
        self.temperature = temperature
        self.max_tokens = max_tokens

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        prompt = f"{system_prompt.strip()}\n\n{user_prompt.strip()}"
        return self.client.query(
            prompt,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )


def _dotenv_value(name: str) -> Optional[str]:
    """Read a simple KEY=VALUE entry from the nearest .env without mutating os.environ."""

    for env_path in _candidate_env_paths():
        if not env_path.exists():
            continue
        for line in env_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, value = stripped.split("=", 1)
            if key.strip() != name:
                continue
            return _strip_env_quotes(value.strip())
    return None


def _candidate_env_paths() -> list[Path]:
    paths: list[Path] = []
    for base in (Path.cwd(), Path(__file__).resolve()):
        current = base if base.is_dir() else base.parent
        for parent in (current, *current.parents):
            candidate = parent / ".env"
            if candidate not in paths:
                paths.append(candidate)
    return paths


def _strip_env_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        return value[1:-1]
    return value
