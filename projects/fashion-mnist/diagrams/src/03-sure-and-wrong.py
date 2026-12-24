"""Project fashion-mnist, figure 3: how sure and how often right, on test pictures and on pictures of another kind.

Writes diagrams/03-sure-and-wrong.svg. The numbers are read from the section "Confidence" in docs/EVALUATION.md.
"""
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from garments import PROJECT, SWAPPED, X, paint  # noqa: E402
from figkit import Box, Figure  # noqa: E402

report = (PROJECT / "docs" / "EVALUATION.md").read_text(encoding="utf-8")
other = {name.strip(): (float(s), float(r)) for name, s, r in
         re.findall(r"^(upside down|light and dark swapped) +([\d.]+)% +[\d.]+% +([\d.]+)%", report, re.M)}
bands = [(int(n), float(s)) for n, s in re.findall(r"^ +[\d.]+ or more +(\d+) +([\d.]+)%", report, re.M)]
sure = sum(n * s for n, s in bands) / 10_000
assert f"{sure:.0f}" == "88" and SWAPPED[3] == ("Bag", "100.0")
rows = [("as in the test set", X[3], sure, 87.12), ("upside down", X[3].reshape(28, 28)[::-1], *other["upside down"]),
        ("light and dark swapped", 1 - X[3], *other["light and dark swapped"])]

fig = Figure(
    "03-sure-and-wrong", "How sure, and how often right",
    "Three rows with two bars each, for the 10,000 test pictures. " + " ".join(
        f"{name[0].upper() + name[1:]}: {s:.0f} percent sure on average, {r:.0f} percent right." for name, _, s, r in rows)
    + " Beside each row stands the same pair of trousers, shown in that way.",
    subtitle="All 10,000 test pictures, changed in the same way. The trousers are one example.", height=540)
for k, (name, picture, s, r) in enumerate(rows):
    y = 112 + 136 * k
    paint(fig, picture, 40, y, 4)
    fig.text(184, y + 24, name, "head")
    for j, (word, v, color) in enumerate((("sure", s, "orange"), ("right", r, "blue"))):
        yy = y + 44 + 32 * j
        fig.text(184, yy + 16, word, "note")
        fig.outline(Box(240, yy, 600, 20), color="rule")
        with fig.data():
            fig.fill(Box(240, yy, 6 * v, 20), color, fit=False)
        fig.text(856, yy + 16, f"{v:.0f} %", "value")
fig.write()
