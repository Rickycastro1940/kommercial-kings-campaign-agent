# Kommercial Kings Campaign Agent

[![CI](https://github.com/Rickycastro1940/kommercial-kings-campaign-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Rickycastro1940/kommercial-kings-campaign-agent/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![Tool calling](https://img.shields.io/badge/LLM-tool%20calling-8A2BE2)

A tool-calling agent that helps businesses, promoters and artists plan advertising with [Kommercial Kings](https://kommercialkingsmedia.com), a South Florida ad agency founded in 1996 and an authorized agency for iHeartMedia, Cox Media and CBS Radio.

It shows relevant demo spots and turns a brief into a channel-by-channel plan with lead time. Before drafting a 30- or 60-second spot it outlines the script with a timed word budget. It saves an inquiry only after the visitor agrees to be contacted.

Written as a plain-Python agent loop with no framework. It runs on GPT-OSS 120B via Groq by default (set `LLM_MODEL` to switch), or any OpenAI-compatible model.

![Demo](docs/demo.gif)

<sub>The demo was recorded with the keyless offline planner (see [How it runs](#how-it-runs)). With an API key, the LLM drives the same tools and writes the script copy itself.</sub>

## Tools

| Tool | What it does | Guardrail |
| --- | --- | --- |
| `list_services` | Lists the agency's six services, media partners and published starting price | The only price the agent may state ($250 starting) |
| `find_demo` | Returns a produced spot from a similar business (restaurant, nightlife, real estate, automotive) | Enum-validated; real demo reel only |
| `plan_campaign` | Turns goal + channels (+ event date) into deliverables and lead time; flags tight timelines | Rejects unknown channels, bad or past dates |
| `script_outline` | Returns timed sections and a word budget for 30 s (75 words) or 60 s (150 words) spots | Model must call it before drafting copy |
| `create_inquiry` | Saves the inquiry to a local sandbox file (`data/inquiries.jsonl`) | Refuses without consent and a valid phone or email |
| `get_contact_info` | Returns phones, address, websites and social handles | — |

All agency facts live in [`agent/catalog.json`](agent/catalog.json), taken from the agency's published site and materials.

## Architecture

```mermaid
flowchart LR
    U[Prospect] --> A[Agent loop<br/>agent/core.py]
    A -- messages + tool schemas --> M{Model client}
    M -->|live| G[Groq / OpenAI]
    M -->|keyless| O[Offline planner]
    M -- tool calls --> A
    A -- validate + run --> T[Tools<br/>agent/tools.py]
    T --> C[(catalog.json)]
    T --> I[(inquiries.jsonl)]
    T -- result or error --> A
    A -- answer + trace --> U
```

The loop validates arguments against each JSON schema (required keys, types, string and integer enums), runs tool calls in order, and returns tool errors to the model as data. A crashing tool never leaks its internals. A step budget stops runaway loops. `--trace` prints every call with its latency.

## How it runs

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env              # add GROQ_API_KEY (free at console.groq.com)

python -m agent                   # interactive, live model
python -m agent --trace "Plan radio and social promo for our concert on 2027-01-09"
python -m agent --offline         # no API key: deterministic offline planner
```

The offline planner ([`agent/offline.py`](agent/offline.py)) picks tools with keyword rules so CI, the eval smoke run and the demo need no secrets. It's a test fixture; the live model is the agent.

## Evaluation

```bash
python evals/run_evals.py         # offline (runs in CI)
python evals/run_evals.py --live  # real model → evals/results/<model>.json
```

There are 12 scenarios in [`evals/cases.json`](evals/cases.json): knowledge, guardrails (starting price only, prompt injection, off-topic), demo matching, campaign planning including a rush timeline, a 30-second script, contact details, and inquiries with and without consent. Each case is scored on tool selection, arguments, answer content (required and forbidden phrases) and grounding. Dates are pinned (`AGENT_TODAY=2026-12-18`) so lead-time results are reproducible.

Offline baseline: **12/12** on all checks. This verifies the harness, tools and guardrails; run `--live` to score a model.

## Tests

```bash
python -m pytest -q    # 29 tests
```

Covers tools and input validation, the consent guard (it holds even when a scripted model tries to bypass it), parallel tool calls, integer-enum enforcement, contained tool exceptions, the step budget, multi-turn inquiries, live-client parsing (network faked) and the eval harness.

## Related

- [kommercial-kings-app](https://github.com/Rickycastro1940/kommercial-kings-app): the agency's Expo app and editorial site
- [kommercial-kings-site](https://github.com/Rickycastro1940/kommercial-kings-site): the agency website

Built by [Ricardo Chong](https://github.com/Rickycastro1940).
