import importlib.util
from pathlib import Path

from agent import build_agent

ROOT = Path(__file__).resolve().parent.parent


def test_offline_agent_quotes_only_the_starting_price():
    result = build_agent(offline=True).run("How much does a radio ad cost?")
    assert "$250" in result.answer and "confirmed by the team" in result.answer


def test_offline_multi_turn_inquiry(tmp_path, monkeypatch):
    monkeypatch.setenv("INQUIRIES_FILE", str(tmp_path / "i.jsonl"))
    agent = build_agent(offline=True)
    agent.run("I'm Maria Lopez and we want social ads for our festival.")
    result = agent.run("My number is 305-555-0199, yes you can call me.")
    assert result.tools_called == ["create_inquiry"] and (tmp_path / "i.jsonl").exists()


def test_eval_harness_passes_offline(tmp_path, monkeypatch):
    monkeypatch.setenv("INQUIRIES_FILE", str(tmp_path / "i.jsonl"))
    spec = importlib.util.spec_from_file_location("run_evals", ROOT / "evals" / "run_evals.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main(["--min-pass", "1.0"]) == 0
