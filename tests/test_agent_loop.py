import json

from agent.core import Agent
from agent.llm import ScriptedClient, ToolCall, Turn
from agent.tools import SYSTEM_PROMPT, TOOLS


def make(turns, max_steps=6):
    client = ScriptedClient(turns)
    return Agent(client, TOOLS, SYSTEM_PROMPT, max_steps=max_steps), client


def test_model_gets_outline_then_writes_script():
    agent, client = make([
        Turn(tool_calls=[ToolCall("c1", "script_outline", {"length_seconds": 30, "business": "Island Grill",
                                                            "offer": "2-for-1 jerk chicken", "call_to_action": "visit"})]),
        Turn(content="Island Grill! Two-for-one jerk chicken all week..."),
    ])
    result = agent.run("write me a 30s spot")
    assert result.tools_called == ["script_outline"]
    assert json.loads(client.requests[1][-1]["content"])["word_budget"] == 75


def test_parallel_tool_calls_all_run():
    agent, client = make([
        Turn(tool_calls=[ToolCall("a", "list_services", {}), ToolCall("b", "get_contact_info", {})]),
        Turn(content="Here you go."),
    ])
    result = agent.run("services and phone?")
    assert result.tools_called == ["list_services", "get_contact_info"]
    assert [m["tool_call_id"] for m in client.requests[1] if m["role"] == "tool"] == ["a", "b"]


def test_integer_enum_is_enforced():
    agent, _ = make([
        Turn(tool_calls=[ToolCall("c1", "script_outline", {"length_seconds": 45, "business": "x", "offer": "y",
                                                            "call_to_action": "z"})]),
        Turn(content="30 or 60 seconds?"),
    ])
    assert "must be one of" in agent.run("45 second spot").steps[0].result["error"]


def test_consent_guard_holds_against_the_model(tmp_path, monkeypatch):
    monkeypatch.setenv("INQUIRIES_FILE", str(tmp_path / "i.jsonl"))
    call = ToolCall("c1", "create_inquiry", {"name": "M", "contact": "m@example.com", "service": "social",
                                             "details": "x", "consent_to_contact": False})
    agent, _ = make([Turn(tool_calls=[call]), Turn(content="May I contact you?")])
    assert not agent.run("hi").steps[0].ok and not (tmp_path / "i.jsonl").exists()


def test_tool_exception_is_contained(monkeypatch):
    def boom():
        raise RuntimeError("database down")

    monkeypatch.setattr(next(t for t in TOOLS if t.name == "get_contact_info"), "func", boom)
    agent, client = make([Turn(tool_calls=[ToolCall("c1", "get_contact_info", {})]), Turn(content="Try later.")])
    result = agent.run("phone?")
    assert result.steps[0].result == {"error": "Tool failed: RuntimeError"}
    assert "database down" not in client.requests[1][-1]["content"]


def test_step_budget():
    agent, _ = make([Turn(tool_calls=[ToolCall(f"c{i}", "list_services", {})]) for i in range(9)], max_steps=2)
    assert agent.run("loop").stopped == "max_steps"
