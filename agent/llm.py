"""Model clients behind one small interface.

The agent loop only needs ``complete(messages, tools) -> Turn``. Three clients
implement it:

* ``OpenAICompatibleClient`` — any OpenAI-style chat API with tool calling
  (Groq by default, OpenAI, or a local server).
* ``ScriptedClient`` — replays fixed turns; used by the unit tests.
* ``OfflinePlanner`` (in ``offline.py``) — deterministic, keyless; used for CI,
  the evaluation harness smoke run and the demo.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Turn:
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)


class LLMClient(Protocol):
    name: str

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Turn: ...


PROVIDERS = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "llama-3.3-70b-versatile"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY", "gpt-4o-mini"),
}


def load_dotenv(path: str | os.PathLike = ".env") -> None:
    """Read KEY=value lines from .env without overriding real environment variables."""
    from pathlib import Path

    for candidate in (Path(path), Path(__file__).resolve().parent.parent / ".env"):
        if not candidate.is_file():
            continue
        for line in candidate.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.removeprefix("export ").split("=", 1) if hasattr(line, "removeprefix") else (
                (line[7:] if line.startswith("export ") else line).split("=", 1))
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
        return


class OpenAICompatibleClient:
    """Calls an OpenAI-compatible ``/chat/completions`` endpoint with tools."""

    def __init__(self, provider: str | None = None, model: str | None = None) -> None:
        load_dotenv()
        provider = (provider or os.getenv("LLM_PROVIDER", "groq")).lower()
        if provider not in PROVIDERS:
            raise ValueError(f"Unknown provider {provider!r}; use one of {sorted(PROVIDERS)}")
        base_url, key_env, default_model = PROVIDERS[provider]
        api_key = os.getenv(key_env)
        if not api_key:
            raise RuntimeError(f"{key_env} is not set. Use --offline or add it to .env.")
        from openai import OpenAI  # imported lazily so tests need no SDK

        self._client = OpenAI(api_key=api_key, base_url=os.getenv("LLM_BASE_URL", base_url))
        self.model = model or os.getenv("LLM_MODEL", default_model)
        self.name = f"{provider}:{self.model}"

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Turn:
        response = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            temperature=0,
        )
        message = response.choices[0].message
        calls = []
        for call in message.tool_calls or []:
            try:
                arguments = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = {"_raw": call.function.arguments}
            calls.append(ToolCall(id=call.id, name=call.function.name, arguments=arguments))
        return Turn(content=message.content, tool_calls=calls)


class ScriptedClient:
    """Returns pre-written turns in order. Records what the agent sent it."""

    name = "scripted"

    def __init__(self, turns: list[Turn]) -> None:
        self._turns = list(turns)
        self.requests: list[list[dict[str, Any]]] = []

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Turn:
        self.requests.append([dict(m) for m in messages])
        if not self._turns:
            return Turn(content="(script exhausted)")
        return self._turns.pop(0)
