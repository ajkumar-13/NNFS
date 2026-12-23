"""Post 04 hero: the 300 spiral points.

Run from anywhere:  python posts/04-dense-layer-class-and-spiral-data/diagrams/src/01-spiral-data.py
Writes posts/04-dense-layer-class-and-spiral-data/diagrams/01-spiral-data.svg.
The points are the X, y of spiral_dataset.py (nnfs.init(), then spiral_data(samples=100, classes=3)).
The same points with the regions of a trained linear layer are in 05-straight-line-regions.py.
"""
import contextlib
import io
import runpy
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, r"C:\Users\admin\Desktop\series-standard\tools")
from figkit import Figure, Box, num  # noqa: E402

SNIPPETS = Path(__file__).resolve().parents[2] / "snippets"


def run(name):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        g = runpy.run_path(str(SNIPPETS / name), run_name="snippet")
    return g, out.getvalue()


data, data_out = run("spiral_dataset.py")
X, y = data["X"], data["y"]
assert X.shape == (300, 2) and y.shape == (300,) and list(np.bincount(y)) == [100, 100, 100]
assert "X: (300, 2) float32" in data_out and "y: (300,) uint8" in data_out

# -- geometry: a square plot of the plane from -1.1 to 1.1 on both axes
LO, HI = -1.1, 1.1
PX, PY, PS = 104, 128, 464                       # plot box x, y, side
TICKS = [-1, -0.5, 0, 0.5, 1]
COLORS = ["blue", "orange", "green"]
SHAPES = ["circle", "square", "triangle"]


fig = Figure(
    "01-spiral-data", "Three spiral arms that no straight cut separates",
    "A scatter plot of all 300 points that spiral_data(samples=100, classes=3) returns after nnfs.init(), the "
    "first feature X[:, 0] across and the second X[:, 1] up, both from minus 1 to 1. Class 0 is drawn as blue "
    "circles, class 1 as orange squares and class 2 as green triangles, 100 points each, each class an arm "
    "that winds out from the origin, and the arms wrap around one another. "
    "A side panel lists X: (300, 2) float32 and y: (300,) uint8.",
    subtitle="spiral_data(samples=100, classes=3) after nnfs.init(): all 300 points.",
    height=720)

# The scatter's frame: the plot square at x 104, y 128, side 464, with the y label above it and the x label
# under the ticks. The points follow.
ax = fig.scatter(Box(PX - 56, PY - 24, PS + 56 + 24, PS + 24 + 48), [], x=(LO, HI, TICKS), y=(LO, HI, TICKS),
                 x_label="X[:, 0], first feature", y_label="X[:, 1], second feature",
                 fmt_x=lambda t: num(t) if t != int(t) else num(int(t)),
                 fmt_y=lambda t: num(t) if t != int(t) else num(int(t)))
assert (ax.x, ax.y, ax.w, ax.h) == (PX, PY, PS, PS)
for k in range(3):
    for (px, py) in X[y == k]:
        assert ax.point(float(px), float(py), SHAPES[k], COLORS[k], size=8) is not None

# -- side panel: the key and the arrays
RX = 624
fig.text(RX, 144, "Key: 100 points per class", "head")
for k in range(3):
    by = 184 + 32 * k
    sw = Box(RX, by - 16, 24, 24)
    fig.fill(sw, COLORS[k] + "-soft", fit=False)
    fig.outline(sw, COLORS[k] + "-line", width=1)
    fig.marker(sw.cx, sw.cy, SHAPES[k], COLORS[k], size=8)
    fig.text(RX + 36, by, f"class {k}, rows {100 * k} to {100 * k + 99}", "label")

fig.text(RX, 328, "The arrays", "head")
fig.text(RX, 360, "X: (300, 2) float32", "code")
fig.text(RX, 384, "y: (300,) uint8", "code")

fig.caption("Each arm turns through a little more than one and a half full turns.")
fig.write()
