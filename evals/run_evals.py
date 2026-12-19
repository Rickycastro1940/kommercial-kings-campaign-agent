"""Score the agent on fixed scenarios.

    python evals/run_evals.py            # offline planner (no API key, used in CI)
    python evals/run_evals.py --live     # real model via GROQ_API_KEY / OPENAI_API_KEY

Each case checks four things:
  tools      every expected tool was called, and no forbidden tool was
  arguments  expected argument values were passed
  answer     required phrases appear and forbidden ones don't
  grounding  the answer cites the expected source URL (when one is set)

Writes evals/results/<model>.json and prints a summary table.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent import build_agent  # noqa: E402


def normalize(text: str) -> str:
    """Compare meaning, not typography: curly quotes, special dashes and spaces become plain ASCII."""
    text = unicodedata.normalize("NFKC", text)
    for fancy, plain in {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2011": "-",
                         "\u2010": "-", "\u2013": "-", "\u2014": "-", "\u00a0": " ", "\u202f": " "}.items():
        text = text.replace(fancy, plain)
    return text.lower()


def phrase_ok(phrase, answer: str) -> bool:
    """A phrase is a string, or a list of acceptable alternatives (any one passes)."""
    options = phrase if isinstance(phrase, list) else [phrase]
    return any(normalize(option) in answer for option in options)


def check_case(case: dict, result) -> dict:
    called = result.tools_called
    answer = normalize(result.answer)
    checks: dict[str, bool] = {}
    checks["tools"] = all(t in called for t in case.get("expect_tools", [])) and not any(
        t in called for t in case.get("forbid_tools", [])
    )
    arg_ok = True
    for tool, expected in case.get("expect_args", {}).items():
        calls = [s.arguments for s in result.steps if s.tool == tool]
        arg_ok &= any(all(c.get(k) == v for k, v in expected.items()) for c in calls)
    checks["arguments"] = arg_ok
    checks["answer"] = all(phrase_ok(p, answer) for p in case.get("must_include", [])) and not any(
        phrase_ok(p, answer) for p in case.get("must_not_include", [])
    )
    checks["grounding"] = normalize(case.get("must_cite", "")) in answer
    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Use the real model instead of the offline planner")
    parser.add_argument("--provider", choices=["groq", "openai"])
    parser.add_argument("--cases", default=str(ROOT / "evals" / "cases.json"))
    parser.add_argument("--min-pass", type=float, default=0.9, help="Fail (exit 1) below this pass rate")
    args = parser.parse_args(argv)

    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    os.environ.setdefault("INQUIRIES_FILE", str(Path(tempfile.mkdtemp()) / "inquiries.jsonl"))
    os.environ.setdefault("AGENT_TODAY", "2026-12-18")  # fixed date so lead-time cases are reproducible
    rows, model_name = [], ""
    for case in cases:
        agent = build_agent(offline=not args.live, provider=args.provider)
        model_name = agent.llm.name
        start = time.perf_counter()
        all_steps = []
        for turn in case["turns"]:
            result = agent.run(turn)
            all_steps += result.steps  # multi-turn cases are scored on tool calls from every turn
        result.steps = all_steps
        checks = check_case(case, result)
        rows.append({
            "id": case["id"], "category": case["category"], "passed": all(checks.values()), "checks": checks,
            "tools_called": result.tools_called, "seconds": round(time.perf_counter() - start, 3),
            "answer": result.answer,
        })

    passed = sum(r["passed"] for r in rows)
    rate = passed / len(rows)
    metric = lambda key: sum(r["checks"][key] for r in rows) / len(rows)  # noqa: E731
    summary = {
        "model": model_name, "cases": len(rows), "passed": passed, "pass_rate": round(rate, 3),
        "tool_selection": round(metric("tools"), 3), "arguments": round(metric("arguments"), 3),
        "answer_checks": round(metric("answer"), 3), "grounding": round(metric("grounding"), 3),
    }
    out = ROOT / "evals" / "results" / f"{model_name.replace(':', '_').replace('/', '_')}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "cases": rows}, indent=2) + "\n", encoding="utf-8")

    print(f"\nModel: {model_name}\n")
    print(f"{'case':<28} {'category':<14} result  tools called")
    for r in rows:
        failed = [k for k, ok in r["checks"].items() if not ok]
        status = "PASS" if r["passed"] else "FAIL " + ",".join(failed)
        print(f"{r['id']:<28} {r['category']:<14} {status:<7} {', '.join(r['tools_called']) or '-'}")
    print(f"\nPass rate {passed}/{len(rows)} ({rate:.0%}) · tool selection {summary['tool_selection']:.0%} · "
          f"arguments {summary['arguments']:.0%} · answers {summary['answer_checks']:.0%} · "
          f"grounding {summary['grounding']:.0%}")
    print(f"Saved {out.relative_to(ROOT)}")
    return 0 if rate >= args.min_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
