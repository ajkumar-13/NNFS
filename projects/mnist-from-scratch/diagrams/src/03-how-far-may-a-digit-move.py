"""Project mnist-from-scratch, figure 3: the accuracy on test digits that were moved by a few pixels.

Writes diagrams/03-how-far-may-a-digit-move.svg. The counts are read from the table in docs/EVALUATION.md.
"""
import re
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from digit import ANSWERS, PROJECT, nine, paint  # noqa: E402
from figkit import Box, Figure  # noqa: E402

report = (PROJECT / "docs" / "EVALUATION.md").read_text(encoding="utf-8")
rows = re.findall(r"^ +(\d)  +(\d+) +(\d+) +(\d+) +(\d+) +([\d.]+)$", report, re.M)
assert [int(r[0]) for r in rows] == list(range(7))
mean = [sum(map(int, r[1:5])) / 400 for r in rows]
assert all(f"{m:.1f}" == r[5] for m, r in zip(mean, rows))
assert [round(m) for m in mean] == [98, 96, 84, 60, 36, 21, 14]

fig = Figure(
    "03-how-far-may-a-digit-move", "How far may a digit move?",
    "A line chart of the percentage of 10,000 test digits read correctly against the distance by which they were moved: "
    + "; ".join(f"{k} pixels, {m:.0f} percent" for k, m in enumerate(mean))
    + ". Below, the same drawn 9 moved to the left: " + "; ".join(f"by {k} pixels, read as {d} with {100 * float(p):.0f} percent" for k, (d, p) in ANSWERS.items()) + ".",
    subtitle="Test digits read correctly, in percent, after moving each of them. Mean of four directions.", height=720)
plot = Box(96, 112, 824, 264)
X = lambda v: plot.x + 40 + (plot.w - 80) * v / 6  # noqa: E731
Y = lambda v: plot.bottom - plot.h * v / 100  # noqa: E731
with fig.data():
    for t in (0, 25, 50, 75, 100):
        fig._path(f"M{plot.x},{Y(t):g}H{plot.right}", "gridline")
        fig.text(plot.x - 8, Y(t) + 4, f"{t}", "tick", anchor="end", snap=False)
    for (a, b), (c, d) in zip(enumerate(mean), list(enumerate(mean))[1:]):
        fig.edge((X(a), Y(b)), (X(c), Y(d)), color="blue", width=2.5)
    for k, m in enumerate(mean):
        fig.marker(X(k), Y(m), "circle", "blue", size=10)
        fig.text(X(k) + 10, Y(m) - 8, f"{m:.0f}", "value", snap=False)
        fig.text(X(k), plot.bottom + 20, f"{k}", "tick", anchor="middle", snap=False)
fig.text(plot.cx, 416, "pixels moved", "note", anchor="middle")
fig.text(40, 464, "One of our own digits, moved to the left", "head")
for i, (k, (d, p)) in enumerate(ANSWERS.items()):
    x = 40 + 220 * i
    paint(fig, np.roll(nine(), -k, 1), x, 488, 5)
    fig.text(x + 148, 528, "not moved" if k == 0 else f"{k} pixels", "note")
    fig.text(x + 148, 556, f"read as {d}", "value", color="green" if d == 9 else "red")
    fig.text(x + 148, 580, f"{100 * float(p):.0f} % sure", "note")
fig.write()
