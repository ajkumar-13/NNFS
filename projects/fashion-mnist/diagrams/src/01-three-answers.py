"""Project fashion-mnist, figure 1 (hero): three test pictures, the network's answers, and how sure it is of them.

Writes diagrams/01-three-answers.svg.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from garments import ANSWERS, X, paint  # noqa: E402
from figkit import Box, Figure  # noqa: E402

WHAT = {3: "a pair of trousers", 255: "a pullover", 1300: "a bag in the shape of a llama"}
fig = Figure(
    "01-three-answers", "Three pictures, three answers",
    "Three real test pictures of 28 by 28 pixels, with the network's answer below each. " + " ".join(
        f"{WHAT[i][0].upper() + WHAT[i][1:]}: the network says {a}, {s} percent sure, which is {'right' if a == t else 'wrong'}."
        for i, (t, a, s) in ANSWERS.items()),
    subtitle="Below each picture: the network's answer, and how sure it says it is.", height=540)
for k, (i, (truth, answer, sure)) in enumerate(ANSWERS.items()):
    x = 40 + 304 * k
    paint(fig, X[i], x, 120, 9)
    fig.text(x, 404, WHAT[i], "note")
    fig.text(x, 436, f"“{answer}”", "head", color="green" if answer == truth else "red")
    fig.text(x + 252, 436, f"{sure} %", "value", anchor="end")
    with fig.data():
        fig.fill(Box(x, 448, 252 * float(sure) / 100, 12), "blue", fit=False)
    fig.outline(Box(x, 448, 252, 12), color="rule")
    fig.text(x, 484, "right" if answer == truth else "wrong", "note", color="green" if answer == truth else "red")
fig.write()
