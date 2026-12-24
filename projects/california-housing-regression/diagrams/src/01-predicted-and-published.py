"""Project california-housing-regression, figure 1: the network's predictions against the published values.

Writes diagrams/01-predicted-and-published.svg, and a copy for docs/ARCHITECTURE.md. Every fourth of the 4,128 tested block groups is drawn.
"""
import numpy as np
from housing import PROJECT, dots, test_fold

from figkit import Box, Figure

published, predicted = test_fold()
v, p = published[::4], predicted[::4]
cap = v >= 500_001
assert len(v) == 1032 and p.max() < 600_000 and p.min() > 0
fig = Figure(
    "01-predicted-and-published", "Every dot is a neighbourhood",
    "A scatter chart of 1,032 test neighbourhoods. Horizontally the published median value, vertically the network's "
    "prediction, both from 0 to 600,000 dollars. The points form a broad band along the diagonal, which gets wider to "
    f"the right. {int(cap.sum())} of the points stand in one vertical line at 500,001 dollars.",
    subtitle="A quarter of the 4,128 neighbourhoods in the test. On the dashed line, the prediction is exactly right.",
    height=720)
plot = Box(140, 112, 620, 500)
X = lambda d: plot.x + plot.w * d / 600_000  # noqa: E731
Y = lambda d: plot.bottom - plot.h * d / 600_000  # noqa: E731
with fig.data():
    for t in range(0, 600_001, 100_000):
        fig._path(f"M{plot.x},{Y(t):g}H{plot.right}", "gridline")
        fig.text(plot.x - 8, Y(t) + 4, f"{t:,}", "tick", anchor="end", snap=False)
        fig.text(X(t), plot.bottom + 20, f"{t:,}", "tick", anchor="middle", snap=False)
    fig.edge((X(0), Y(0)), (X(600_000), Y(600_000)), color="ink-muted", dash="proj")
    dots(fig, X(v[~cap]), Y(p[~cap]), 3, "blue")
    dots(fig, X(v[cap]), Y(p[cap]), 3, "orange")
fig.text(plot.x, 100, "predicted, in dollars", "note")
fig.text(plot.cx, 656, "published value, in dollars", "note", anchor="middle")
fig.text(784, 220, "What is this?", "head", color="orange")
fig.text(784, 244, "So many of them,", "note")
fig.text(784, 264, "all recorded as", "note")
fig.text(784, 284, "500,001 dollars", "note")
written = fig.write()
# The architecture document of the project shows the same figure.
copy = PROJECT / "docs" / "diagrams" / written.name
copy.parent.mkdir(exist_ok=True)
copy.write_bytes(written.read_bytes())
assert np.isfinite(p).all()
