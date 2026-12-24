"""Project binary-classifier, figure 1: the 200 test points.

Writes diagrams/01-two-moons.svg.
"""
from moons import points, run

from figkit import Box, Figure

_, xy, labels = run("he")
assert len(xy) == 200 and (labels == 0).sum() == 106
fig = Figure(
    "01-two-moons", "Where does one moon end?",
    "A chart of 200 points in the plane. 106 circles form an arch, 94 squares form a bowl, and each reaches into the "
    "opening of the other without touching it.",
    subtitle="The 200 points of the test. A network gets the position of a point and says: circle or square?", height=540)
plot = Box(120, 104, 720, 380)
SCALE = 180
X = lambda v: plot.cx + (v - 0.5) * SCALE  # noqa: E731
Y = lambda v: plot.cy - (v - 0.25) * SCALE  # noqa: E731
assert X(xy[:, 0].min()) > plot.x and X(xy[:, 0].max()) < plot.right
assert Y(xy[:, 1].max()) > plot.y and Y(xy[:, 1].min()) < plot.bottom
with fig.data():
    for v in (-1, 0, 1, 2):
        fig._path(f"M{X(v):g},{plot.y}V{plot.bottom}", "gridline")
        fig.text(X(v), plot.bottom + 20, f"{v}".replace("-", "\u2212"), "tick", anchor="middle", snap=False)
    for v in (0, 1):
        fig._path(f"M{plot.x},{Y(v):g}H{plot.right}", "gridline")
        fig.text(plot.x - 8, Y(v) + 4, f"{v}", "tick", anchor="end", snap=False)
    points(fig, X, Y, xy, labels, 5)
fig.write()
