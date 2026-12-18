"""The agent loop: plain Python, no framework.

Each turn: send the conversation and tool schemas to the model, run every tool
call it asks for, append the results, and repeat until the model answers in
text or the step budget runs out. Tool errors go back to the model as data so
it can recover; they never crash the loop.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .llm import LLMClient, ToolCall


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    func: Callable[..., Any]

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": self.parameters},
        }


class ToolError(Exception):
    """Raised by a tool for bad input. The message is shown to the model."""


@dataclass
class Step:
    tool: str
    arguments: dict[str, Any]
    result: Any
    ok: bool
    ms: float


@dataclass
class RunResult:
    answer: str
    steps: list[Step] = field(default_factory=list)
    stopped: str = "answered"  # answered | max_steps

    @property
    def tools_called(self) -> list[str]:
        return [s.tool for s in self.steps]


def _validate(tool: Tool, arguments: dict[str, Any]) -> dict[str, Any]:
    """Light JSON-schema check: required keys, enums and basic types."""
    props = tool.parameters.get("properties", {})
    missing = [k for k in tool.parameters.get("required", []) if k not in arguments]
    if missing:
        raise ToolError(f"Missing required argument(s): {', '.join(missing)}")
    unknown = [k for k in arguments if k not in props]
    if unknown:
        raise ToolError(f"Unknown argument(s): {', '.join(unknown)}")
    types = {"string": str, "boolean": bool, "integer": int, "number": (int, float)}
    for key, value in arguments.items():
        spec = props[key]
        expected = types.get(spec.get("type", ""))
        if expected and not isinstance(value, expected) or (spec.get("type") == "integer" and isinstance(value, bool)):
            raise ToolError(f"Argument {key!r} must be {spec['type']}")
        if "enum" in spec and value not in spec["enum"]:
            raise ToolError(f"Argument {key!r} must be one of {spec['enum']}")
    return arguments


class Agent:
    def __init__(self, llm: LLMClient, tools: list[Tool], system_prompt: str, max_steps: int = 6) -> None:
        self.llm = llm
        self.tools = {t.name: t for t in tools}
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.history: list[dict[str, Any]] = []

    def _run_tool(self, call: ToolCall) -> Step:
        start = time.perf_counter()
        tool = self.tools.get(call.name)
        try:
            if tool is None:
                raise ToolError(f"Unknown tool {call.name!r}")
            result, ok = tool.func(**_validate(tool, call.arguments)), True
        except ToolError as error:
            result, ok = {"error": str(error)}, False
        except Exception as error:  # a bug in a tool must not leak a stack trace to users
            result, ok = {"error": f"Tool failed: {type(error).__name__}"}, False
        return Step(call.name, call.arguments, result, ok, round((time.perf_counter() - start) * 1000, 2))

    def run(self, user_message: str) -> RunResult:
        self.history.append({"role": "user", "content": user_message})
        messages = [{"role": "system", "content": self.system_prompt}, *self.history]
        schemas = [t.schema() for t in self.tools.values()]
        steps: list[Step] = []
        for _ in range(self.max_steps):
            turn = self.llm.complete(messages, schemas)
            if not turn.tool_calls:
                answer = (turn.content or "").strip()
                self.history.append({"role": "assistant", "content": answer})
                return RunResult(answer, steps)
            messages.append({
                "role": "assistant",
                "content": turn.content or "",
                "tool_calls": [
                    {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
                    for c in turn.tool_calls
                ],
            })
            for call in turn.tool_calls:
                step = self._run_tool(call)
                steps.append(step)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(step.result)})
        answer = "I couldn't finish that request. Please contact the team directly."
        self.history.append({"role": "assistant", "content": answer})
        return RunResult(answer, steps, stopped="max_steps")
