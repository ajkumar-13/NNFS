"""Project california-housing-regression, figure 3: the network and its five rivals in the usual test and in unseen places.

Writes diagrams/03-seen-and-unseen-places.svg. The numbers are read from the section "New places" of docs/EVALUATION.md.
"""
import re

from housing import REPORT

from figkit import Box, Figure

rows = {}
for name, rmse in re.findall(r"^  (training mean|least-squares line|line with products|five nearest|ten, place \+ income|network) +\$ *([\d,]+) +\$", REPORT, re.M):
    rows.setdefault(name, []).append(int(rmse.replace(",", "")))
assert len(rows) == 6 and all(len(r) >= 2 for r in rows.values()), rows
NAMES = {"training mean": "Always the mean", "least-squares line": "Straight line", "line with products": "Line with products",
         "five nearest": "Five nearest", "ten, place + income": "Ten, place and income", "network": "Network"}
fig = Figure(
    "03-seen-and-unseen-places", "Who still knows the way?",
    "Pairs of bars: the RMSE in dollars when neighbourhoods are dealt one by one, and when whole squares are held back. "
    + "; ".join(f"{NAMES[k]}: {a:,} and {b:,}" for k, (a, b, *_) in rows.items()) + ".",
    subtitle="The error (RMSE) in dollars. Shorter is better.", height=540)
plot = Box(220, 136, 580, 340)
X = lambda d: plot.x + plot.w * d / 120_000  # noqa: E731
with fig.data():
    for t in range(0, 120_001, 20_000):
        fig._path(f"M{X(t):g},{plot.y}V{plot.bottom}", "gridline")
        fig.text(X(t), plot.bottom + 20, f"{t:,}", "tick", anchor="middle", snap=False)
for k, (name, (kind, strict, *_)) in enumerate(rows.items()):
    y = plot.y + 8 + 56 * k
    fig.text(plot.x - 12, y + 28, NAMES[name], "label", anchor="end")
    with fig.data():
        for j, (value, color) in enumerate(((kind, "blue"), (strict, "orange"))):
            fig.fill(Box(plot.x, y + 24 * j, X(value) - plot.x, 20), color, fit=False)
            fig.text(X(value) + 8, y + 24 * j + 15, f"{value:,}", "value", snap=False)
fig.legend(220, 112, [("blue", "among known neighbours"), ("orange", "in unknown places")], direction="row")
fig.write()
