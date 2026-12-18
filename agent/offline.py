"""A deterministic, keyless stand-in for the LLM.

Keyword rules choose the same tools a model would, so CI, the eval smoke run
and the demo work without an API key. It is a test fixture, not the product:
set ``GROQ_API_KEY`` (or ``OPENAI_API_KEY``) to run the real agent.
"""
from __future__ import annotations

import json
import re
from typing import Any

from .llm import ToolCall, Turn

CONTACT_VALUE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+|\+?\d[\d\s().-]{9,}\d")
NO_CONSENT = re.compile(r"\b(don'?t|do not|no)\s+(contact|email|call|reach|text)", re.I)
CONSENT = re.compile(r"\b(yes|you can|ok(ay)?|sure|agree|please)\b.*\b(contact|email|call|reach|text|follow up)\b|"
                     r"\b(call|text|email|contact) me\b", re.I)
NAME = re.compile(r"\b(?:[Ii]'?m|[Mm]y name is|[Tt]his is)\s+([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)")
DATE = re.compile(r"\b(20\d\d-\d\d-\d\d)\b")
INDUSTRY = [("nightlife", r"club|festival|concert|nightlife|party|lounge|event"),
            ("restaurant", r"restaurant|food|patt(y|ies)|grill|cafe|retail|store"),
            ("real-estate", r"real estate|realtor|homes?|property|listing"),
            ("automotive", r"auto|car|oil change|dealership|mechanic")]
GOAL = [("event-promo", r"event|concert|festival|party|show|club"),
        ("real-estate", r"real estate|realtor|homes?|property"),
        ("product-launch", r"launch|new product|opening"),
        ("brand-commercial", r"brand|commercial|business|store|restaurant")]
CHANNEL_WORDS = [("radio", r"radio"), ("social", r"social|instagram|tiktok|meta|facebook|reels"),
                 ("youtube", r"youtube"), ("tv", r"\btv\b|television|broadcast"),
                 ("billboard", r"billboard|outdoor"), ("digital", r"digital ads?|google ads")]
SERVICE_FOR = {"radio": "voiceover", "social": "social", "youtube": "video", "tv": "video",
               "billboard": "billboard", "digital": "digital"}


def _first(table, text, default=None):
    return next((label for label, pattern in table if re.search(pattern, text, re.I)), default)


class OfflinePlanner:
    name = "offline-planner"

    def __init__(self) -> None:
        self._n = 0

    def _call(self, tool: str, **arguments: Any) -> ToolCall:
        self._n += 1
        return ToolCall(id=f"call_{self._n}", name=tool, arguments=arguments)

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Turn:
        if messages[-1]["role"] == "tool":
            return Turn(content=self._compose(messages))
        users = [m["content"] for m in messages if m["role"] == "user"]
        text, everything = users[-1], " ".join(users)
        channels = [c for c, p in CHANNEL_WORDS if re.search(p, everything, re.I)]
        contact = CONTACT_VALUE.search(everything)
        name = NAME.search(everything)
        consent = bool(CONSENT.search(text)) and not NO_CONSENT.search(text)

        if contact and consent and name:
            service = SERVICE_FOR.get(channels[0], "voiceover") if channels else "voiceover"
            return Turn(tool_calls=[self._call("create_inquiry", name=name.group(1), contact=contact.group(0).strip(),
                                               service=service, details=text[:300], consent_to_contact=True)])
        if re.search(r"\b(phone|number|address|where are you|located|contact|instagram|tiktok)\b", text, re.I) \
                and not re.search(r"\bscript\b", text, re.I):
            return Turn(tool_calls=[self._call("get_contact_info")])
        if re.search(r"\b(demo|sample|example|hear|listen|portfolio)\b", text, re.I):
            return Turn(tool_calls=[self._call("find_demo", industry=_first(INDUSTRY, everything, "restaurant"))])
        if re.search(r"\b(script|write|copy|draft)\b", text, re.I):
            length = 60 if re.search(r"\b60\b|minute", text) else 30
            business = re.search(r"\bfor ([A-Z][\w'&]*(?:\s[A-Z][\w'&]*)*)", text)
            offer = re.search(r"\b(?:offer|promoting|promote|special|deal)[:\s]+([^.,;]+)", text, re.I)
            return Turn(tool_calls=[self._call(
                "script_outline", length_seconds=length,
                business=business.group(1) if business else "your business",
                offer=offer.group(1).strip() if offer else "your main offer",
                call_to_action="call or visit today")])
        if channels and re.search(r"\b(plan|campaign|promot|advertis|run|need|want|book)\w*", text, re.I):
            date = DATE.search(everything)
            args = {"goal": _first(GOAL, everything, "other"), "channels": ", ".join(channels)}
            if date:
                args["event_date"] = date.group(1)
            return Turn(tool_calls=[self._call("plan_campaign", **args)])
        if re.search(r"\b(service|offer|do you do|price|cost|how much|rate|radio|video|billboard|social|partner)\w*",
                     text, re.I):
            category = channels[0] if channels else ""
            return Turn(tool_calls=[self._call("list_services", category=category)] if category
                        else [self._call("list_services")])
        return Turn(content="I can help you plan radio, video, social and billboard advertising with Kommercial "
                            "Kings: services, demo spots, campaign plans and 30/60-second script outlines.")

    @staticmethod
    def _compose(messages: list[dict[str, Any]]) -> str:
        names = {c["id"]: c["function"]["name"] for m in messages if m.get("tool_calls") for c in m["tool_calls"]}
        last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
        parts = []
        for m in messages[last_user:]:
            if m["role"] != "tool":
                continue
            name, r = names.get(m["tool_call_id"]), json.loads(m["content"])
            if "error" in r:
                parts.append(f"I couldn't complete that step: {r['error']}")
            elif name == "list_services":
                lines = [f"- {s['title']}: {s['summary']}" for s in r["services"]]
                parts.append("Here's what Kommercial Kings does:\n" + "\n".join(lines)
                             + f"\n{r['media_partners']} {r['pricing_note']}")
            elif name == "find_demo":
                parts.append(f"Listen to \"{r['title']}\" ({r['length']}): {r['description']} "
                             f"Hear it at {r['listen_at']}.")
            elif name == "plan_campaign":
                lines = [f"- {d['channel'].title()}: {d['deliverable']}" for d in r["deliverables"]]
                timing = f"\n{r['days_until_event']} days out. {r['timing']}" if "days_until_event" in r else ""
                parts.append("Campaign plan:\n" + "\n".join(lines) + timing + f"\n{r['pricing_note']}")
            elif name == "script_outline":
                lines = [f"- {s['section']} ({s['from_s']}-{s['to_s']}s, up to {s['max_words']} words)"
                         for s in r["sections"]]
                i = r["inputs"]
                parts.append(f"{r['length_seconds']}-second spot for {i['business']}, about {r['word_budget']} words:\n"
                             + "\n".join(lines) + f"\nOffer: {i['offer']}. Close with: {i['call_to_action']}.")
            elif name == "create_inquiry":
                parts.append(f"Got it. Your inquiry is saved (reference {r['inquiry_id']}) and the team will reach out.")
            elif name == "get_contact_info":
                parts.append(f"Call {' or '.join(r['phones'])}. Address: {r['address']}. "
                             f"Online: {r['websites'][0]} · Instagram {r['social']['instagram']}.")
        return "\n\n".join(parts)
