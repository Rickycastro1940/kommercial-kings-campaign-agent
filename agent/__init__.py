"""Kommercial Kings campaign agent."""
from __future__ import annotations

from .core import Agent, RunResult, Step, Tool, ToolError
from .tools import SYSTEM_PROMPT, TOOLS


def build_agent(offline: bool = False, provider: str | None = None, model: str | None = None) -> Agent:
    if offline:
        from .offline import OfflinePlanner

        llm = OfflinePlanner()
    else:
        from .llm import OpenAICompatibleClient

        llm = OpenAICompatibleClient(provider=provider, model=model)
    return Agent(llm, TOOLS, SYSTEM_PROMPT)


__all__ = ["Agent", "RunResult", "Step", "Tool", "ToolError", "build_agent"]
