"""Assemble lab2-preference-rl/slides.html from Lab 1's engine + Lab 2 body + demos. Run on cyrus from the P2 folder."""
import os
import re

R = "lpt-llm-labs"
lab1 = open(f"{R}/lab1-pretraining-sft/slides.html", encoding="utf-8").read()
body = open(f"{R}/_src/lab2_body.html", encoding="utf-8").read()
demos = open(f"{R}/_src/lab2_demos.js", encoding="utf-8").read()

head = lab1[:lab1.index('<div id="stage"><div id="deck">') + len('<div id="stage"><div id="deck">')]
head = re.sub(r"<title>.*?</title>", "<title>Lab 2 · How an LLM is made: preference training and RL</title>", head)
tail_start = lab1.index("</div></div>\n<div id=\"hint\">")
engine_end = lab1.index("  // ---------- demo: counting language model")
ending = lab1[lab1.index("  setTimeout(()=>{const h"):]
engine = lab1[tail_start:engine_end].replace("'lpt-lab1'", "'lpt-lab2'").replace("lpt-presenter", "lpt-presenter-2")

body = body.replace(
    "A moving target: labs now train against it. In our tests in December 2026, current Claude models resisted all 20 of our sycophancy probes.",
    "A moving target: labs now train against it. In our tests in December 2026, two current Claude models never "
    "gave in on any of our 20 sycophancy prompts (5 runs each).")
for f in ("c", "d"):
    svg = open(f"lab1_traps/qr_{f}.svg", encoding="utf-8").read()
    svg = re.sub(r"<\?xml[^>]*\?>", "", svg).strip()
    svg = re.sub(r'width="[^"]*" height="[^"]*"', f'role="img" aria-label="QR code for form {f.upper()}"', svg, count=1)
    body = body.replace(f"<!--QR_{f.upper()}-->", svg)
assert "<!--QR_" not in body

out = head + "\n\n" + body + "\n\n" + engine + demos + "\n" + ending
os.makedirs(f"{R}/lab2-preference-rl", exist_ok=True)
open(f"{R}/lab2-preference-rl/slides.html", "w", encoding="utf-8").write(out)
print("slides:", out.count('<section class="slide'), "| size", len(out))
