"""Project california-housing-regression, figure 3: the four rivals in the usual test and in unseen places.

Writes diagrams/03-seen-and-unseen-places.svg. The numbers are read from the section "New places" of docs/EVALUATION.md.
"""
import re

from housing import REPORT

from figkit import Box, Figure

rows = {}
for name, rmse in re.findall(r"^  (training mean|least-squares line|five nearest|network) +\$ *([\d,]+) +\$", REPORT, re.M):
    rows.setdefault(name, []).append(int(rmse.replace(",", "")))
assert len(rows) == 4 and all(len(r) >= 2 for r in rows.values()), rows
NAMES = {"training mean": "Always the mean", "least-squares line": "Straight line",
         "five nearest": "Five nearest", "network": "Network"}
fig = Figure(
    "03-seen-and-unseen-places", "Who still knows the way?",
    "Pairs of bars: the RMSE in dollars when neighbourhoods are dealt one by one, and when whole squares are held back. "
    + "; ".join(f"{NAMES[k]}: {a:,} and {b:,}" for k, (a, b, *_) in rows.items()) + ".",
    subtitle="The error (RMSE) in dollars. Shorter is better.", height=540)
plot = Box(200, 136, 600, 328)
X = lambda d: plot.x + plot.w * d / 120_000  # noqa: E731
with fig.data():
    for t in range(0, 120_001, 20_000):
        fig._path(f"M{X(t):g},{plot.y}V{plot.bottom}", "gridline")
        fig.text(X(t), plot.bottom + 20, f"{t:,}", "tick", anchor="middle", snap=False)
for k, (name, (kind, strict, *_)) in enumerate(rows.items()):
    y = plot.y + 12 + 80 * k
    fig.text(plot.x - 12, y + 32, NAMES[name], "label", anchor="end")
    with fig.data():
        for j, (value, color) in enumerate(((kind, "blue"), (strict, "orange"))):
            fig.fill(Box(plot.x, y + 28 * j, X(value) - plot.x, 24), color, fit=False)
            fig.text(X(value) + 8, y + 28 * j + 17, f"{value:,}", "value", snap=False)
fig.legend(200, 112, [("blue", "among known neighbours"), ("orange", "in unknown places")], direction="row")
fig.write()
