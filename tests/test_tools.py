import json

import pytest

from agent import tools
from agent.core import ToolError
from agent.tools import TOOLS, create_inquiry, find_demo, get_contact_info, list_services, plan_campaign, script_outline


def test_list_services_includes_partners_and_starting_price():
    result = list_services()
    assert len(result["services"]) == 6
    assert "iHeartMedia" in result["media_partners"] and "$250" in result["pricing_note"]


def test_list_services_filters_by_channel():
    ids = [s["id"] for s in list_services("radio")["services"]]
    assert ids == ["voiceover"]


def test_unknown_filter_falls_back_to_everything():
    assert len(list_services("hologram")["services"]) == 6


def test_find_demo_by_industry():
    demo = find_demo("automotive")
    assert "Mobil 1" in demo["title"] and demo["listen_at"].startswith("https://")


def test_plan_campaign_lists_deliverables_and_lead_time(monkeypatch):
    monkeypatch.setenv("AGENT_TODAY", "2026-12-18")
    plan = plan_campaign("event-promo", "radio, social", "2027-01-09")
    assert [d["channel"] for d in plan["deliverables"]] == ["radio", "social"]
    assert plan["days_until_event"] == 22 and "Enough runway" in plan["timing"]


def test_plan_campaign_flags_a_tight_timeline(monkeypatch):
    monkeypatch.setenv("AGENT_TODAY", "2026-12-18")
    assert "Tight" in plan_campaign("event-promo", "radio", "2026-12-26")["timing"]


@pytest.mark.parametrize("channels,date,message", [
    ("radio, carrier pigeon", "", "channels must be"),
    ("radio", "next friday", "YYYY-MM-DD"),
    ("radio", "2020-01-01", "in the past"),
])
def test_plan_campaign_rejects_bad_input(monkeypatch, channels, date, message):
    monkeypatch.setenv("AGENT_TODAY", "2026-12-18")
    with pytest.raises(ToolError, match=message):
        plan_campaign("event-promo", channels, date)


def test_script_outline_word_budget_and_timing():
    outline = script_outline(60, "Island Grill", "two-for-one jerk chicken", "visit today")
    assert outline["word_budget"] == 150
    assert outline["sections"][0]["from_s"] == 0 and outline["sections"][-1]["to_s"] == 60
    assert sum(s["max_words"] for s in outline["sections"]) <= outline["word_budget"]


def test_script_outline_requires_inputs():
    with pytest.raises(ToolError):
        script_outline(30, " ", "offer", "cta")


def test_inquiry_requires_consent(tmp_path, monkeypatch):
    monkeypatch.setenv("INQUIRIES_FILE", str(tmp_path / "i.jsonl"))
    with pytest.raises(ToolError, match="not agreed"):
        create_inquiry("Maria", "305-555-0199", "voiceover", "radio ads", consent_to_contact=False)
    assert not (tmp_path / "i.jsonl").exists()


def test_inquiry_validates_contact_and_service(tmp_path, monkeypatch):
    monkeypatch.setenv("INQUIRIES_FILE", str(tmp_path / "i.jsonl"))
    with pytest.raises(ToolError, match="contact"):
        create_inquiry("Maria", "call me maybe", "voiceover", "x", consent_to_contact=True)
    with pytest.raises(ToolError, match="service"):
        create_inquiry("Maria", "maria@example.com", "skywriting", "x", consent_to_contact=True)


def test_inquiry_is_written(tmp_path, monkeypatch):
    path = tmp_path / "i.jsonl"
    monkeypatch.setenv("INQUIRIES_FILE", str(path))
    result = create_inquiry("Maria Lopez", "maria@example.com", "social", "concert promo", consent_to_contact=True)
    assert json.loads(path.read_text())["id"] == result["inquiry_id"]


def test_contact_info():
    info = get_contact_info()
    assert "954-931-3745" in info["phones"] and "Miami Gardens" in info["address"]


def test_every_tool_has_a_valid_schema():
    for tool in TOOLS:
        fn = tool.schema()["function"]
        assert fn["name"] and fn["description"]
        assert set(fn["parameters"]["required"]) <= set(fn["parameters"]["properties"])


def test_catalog_demo_industries_match_schema_enum():
    enum = next(t for t in TOOLS if t.name == "find_demo").parameters["properties"]["industry"]["enum"]
    assert enum == tools.INDUSTRIES
