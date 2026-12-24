"""Project fashion-mnist, figure 2: how sure the network says it is, against how often it is right.

Writes diagrams/02-says-and-is.svg. The numbers are read from the first table of the section "Confidence" in docs/EVALUATION.md.
"""
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(next(p / "series-standard" / "tools" for p in PROJECT.parents
                            if (p / "series-standard" / "tools" / "figkit.py").exists())))
from figkit import Box, Figure  # noqa: E402

report = (PROJECT / "docs" / "EVALUATION.md").read_text(encoding="utf-8")
rows = [(float(a), int(n), float(s), float(r)) for a, n, s, r in
        re.findall(r"^ +([\d.]+) or more +(\d+) +([\d.]+)% +([\d.]+)%$", report, re.M)]
assert len(rows) == 7 and sum(n for _, n, _, _ in rows) == 10_000

fig = Figure(
    "02-says-and-is", "Does it keep its word?",
    "A chart with seven points close to the diagonal on which the network would be right exactly as often as it says. "
    + "; ".join(f"{s:.0f} percent sure, {r:.0f} percent right, {n:,} pictures" for _, n, s, r in rows) + ".",
    subtitle="The 10,000 test pictures in seven groups. On the dashed line, both numbers would be equal.", height=540)
plot = Box(120, 112, 560, 344)
X = lambda v: plot.x + plot.w * (v - 30) / 70  # noqa: E731
Y = lambda v: plot.bottom - plot.h * (v - 30) / 70  # noqa: E731
with fig.data():
    for t in range(30, 101, 10):
        fig._path(f"M{plot.x},{Y(t):g}H{plot.right}", "gridline")
        fig.text(plot.x - 8, Y(t) + 4, f"{t}", "tick", anchor="end", snap=False)
        fig.text(X(t), plot.bottom + 20, f"{t}", "tick", anchor="middle", snap=False)
    fig.edge((X(30), Y(30)), (X(100), Y(100)), color="ink-muted", dash="proj")
    for _, _, s, r in rows:
        fig.marker(X(s), Y(r), "circle", "blue", size=12)
fig.text(plot.x, 100, "right, in percent", "note")
fig.text(plot.cx, 500, "sure on average, in percent", "note", anchor="middle")
fig.text(728, 136, "pictures in each group", "head")
for k, (_, n, s, _) in enumerate(rows):
    fig.text(728, 168 + 28 * k, f"{s:.1f} % sure", "note")
    fig.text(912, 168 + 28 * k, f"{n:,}", "value", anchor="end")
fig.write()
