"""Record docs/demo.gif from real CLI runs (offline planner, so no API key).

    python scripts/make_demo_gif.py

Each prompt is run through ``python -m agent --offline --trace``; the captured
output is replayed as a terminal animation.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
PROMPTS = [
    "Plan radio and social promo for our concert on 2027-01-09",
    "Write a 30 second radio script for Island Grill, offer: two-for-one jerk chicken",
    "I'm Maria Lopez, 305-555-0199, we want radio ads, yes you can call me",
]
TITLE = "kommercial-kings-campaign-agent"
W, H, PAD, COLS = 1000, 620, 22, 88
BG, FG, DIM, GREEN, CYAN, YELLOW = "#0d1117", "#e6edf3", "#8b949e", "#3fb950", "#58a6ff", "#d29922"
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"


def run(prompt: str) -> list[str]:
    env = {**os.environ, "INQUIRIES_FILE": str(Path(tempfile.mkdtemp()) / "inquiries.jsonl"),
           "AGENT_TODAY": "2026-12-18"}
    out = subprocess.run([sys.executable, "-m", "agent", "--offline", "--trace", prompt],
                         cwd=ROOT, capture_output=True, text=True, env=env, check=True).stdout
    lines = []
    for raw in out.splitlines():
        if raw.startswith("[model:"):
            continue
        lines += textwrap.wrap(raw, COLS, subsequent_indent="  ") or [""]
    return lines


def color(line: str) -> str:
    if line.startswith("$"):
        return GREEN
    if line.lstrip().startswith("→"):
        return YELLOW
    if line.startswith("Agent:"):
        return CYAN
    if line.lstrip().startswith(("Audio and video", "Hear it at")):
        return DIM
    return FG


def main() -> None:
    font = ImageFont.truetype(FONT_PATH, 15)
    line_h = 21
    max_lines = (H - 70) // line_h
    frames, durations, screen = [], [], []

    def snap(ms: int) -> None:
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, W, 34], fill="#161b22")
        for i, c in enumerate(["#ff5f56", "#ffbd2e", "#27c93f"]):
            d.ellipse([16 + i * 22, 11, 28 + i * 22, 23], fill=c)
        d.text((W // 2 - len(TITLE) * 4, 9), TITLE, font=font, fill=DIM)
        previous = FG
        for i, line in enumerate(screen[-max_lines:]):
            fill = previous if line.startswith("  ") and not line.lstrip().startswith(("→", "Source")) else color(line)
            previous = fill
            d.text((PAD, 50 + i * line_h), line, font=font, fill=fill)
        frames.append(img.convert("P", palette=Image.ADAPTIVE, colors=32))
        durations.append(ms)

    snap(600)
    for prompt in PROMPTS:
        command = f'$ python -m agent --trace "{prompt}"'
        typed = textwrap.wrap(command, COLS, subsequent_indent="  ")
        for li, full in enumerate(typed):
            screen.append("")
            for n in [*range(0, len(full), 4), len(full)]:
                screen[-1] = full[:n]
                snap(35)
        for line in run(prompt):
            screen.append(line)
            snap(140 if line.strip() else 60)
        snap(1800)
        screen.append("")
    snap(2500)
    out = ROOT / "docs" / "demo.gif"
    out.parent.mkdir(exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=False)
    print(f"Wrote {out.relative_to(ROOT)} ({len(frames)} frames, {out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
