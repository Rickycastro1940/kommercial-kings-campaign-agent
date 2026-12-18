"""Command line: ``python -m agent`` (chat) or ``python -m agent "question"``."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import build_agent


def _load_dotenv() -> None:
    path = Path(".env")
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def _print_result(result, trace: bool) -> None:
    for step in result.steps if trace else []:
        status = "ok" if step.ok else "error"
        print(f"  → {step.tool}({json.dumps(step.arguments)}) [{status}, {step.ms} ms]")
    print(f"\nAgent: {result.answer}\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Kommercial Kings campaign agent")
    parser.add_argument("question", nargs="*", help="Ask one question and exit")
    parser.add_argument("--offline", action="store_true", help="Use the keyless offline planner")
    parser.add_argument("--provider", choices=["groq", "openai"], help="LLM provider (default: groq)")
    parser.add_argument("--model", help="Override the model name")
    parser.add_argument("--trace", action="store_true", help="Show each tool call")
    args = parser.parse_args(argv)
    _load_dotenv()
    try:
        agent = build_agent(offline=args.offline, provider=args.provider, model=args.model)
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 2
    print(f"[model: {agent.llm.name}]")
    if args.question:
        _print_result(agent.run(" ".join(args.question)), args.trace)
        return 0
    print("Plan an ad campaign with Kommercial Kings. Ctrl+C to quit.")
    try:
        while True:
            question = input("You: ").strip()
            if question:
                _print_result(agent.run(question), args.trace)
    except (KeyboardInterrupt, EOFError):
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
