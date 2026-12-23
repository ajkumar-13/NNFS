"""Post 21, the hero: the three tests of one backward pass, and how much of it each of them looks at.

Run from anywhere:  python posts/21-coding-the-full-backpropagation/diagrams/src/01-three-tests.py
Writes posts/21-coding-the-full-backpropagation/diagrams/01-three-tests.svg.
forward_backward.py is run here (runpy; well under a second): the four array shapes and the count of 21 entries
are read from the arrays that it leaves behind. The other two scripts are not needed.
"""
import contextlib
import io
import runpy
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, r"C:\Users\admin\Desktop\series-standard\tools")
from figkit import Figure, Box, dims, rich  # noqa: E402

POST = Path(__file__).resolve().parents[2]
with contextlib.redirect_stdout(io.StringIO()):
    s = runpy.run_path(str(POST / "snippets" / "forward_backward.py"), run_name="snippet")
d1, d2 = s["dense1"], s["dense2"]
ARRAYS = [("dense1", "dweights", d1.dweights.shape), ("dense1", "dbiases", d1.dbiases.shape),
          ("dense2", "dweights", d2.dweights.shape), ("dense2", "dbiases", d2.dbiases.shape)]
assert [a[2] for a in ARRAYS] == [(2, 3), (1, 3), (3, 3), (1, 3)]
assert [a[2] for a in ARRAYS] == [p.shape for p in (d1.weights, d1.biases, d2.weights, d2.biases)]
assert sum(r * c for _, _, (r, c) in ARRAYS) == 21

fig = Figure(
    "01-three-tests", "Three tests, each looking closer than the last",
    "Three rows, one per test of the same network. Row 1, the first loss: one cell stands for one number, compared "
    "with the loss of a uniform guess. Row 2, the shapes: four empty dashed frames of 2 by 3, 1 by 3, 3 by 3 and "
    "1 by 3 for dweights and dbiases of dense1 and dense2, compared with the shapes of the four parameter arrays. "
    "Row 3, the gradient check: the same four arrays with all their cells filled, 21 numbers, compared with 21 "
    "slopes measured with the forward pass alone.",
    subtitle="The same network code each time. Only the third test looks at the values of the gradients.",
    height=540, data_w=True)

LX, GX, RX = 40, 248, 696                       # name of the test, what it looks at, what it is compared with
CELL, STEP = 24, 104                            # one gradient entry; distance from one array to the next
fig.text(GX, 120, "What it looks at", "note")
fig.text(RX, 120, "What it is compared with", "note")
ROWS = [(176, "1. The first loss", "one number", ["the loss of a uniform guess"]),
        (272, "2. The shapes", "four frames", ["the shapes of the", "four parameter arrays"]),
        (380, "3. The gradient check", "all 21 values", ["21 slopes, measured with", "the forward pass alone"])]

for k, (cy, name, sees, against) in enumerate(ROWS):
    if k:
        fig.edge((40, cy - 52), (920, cy - 52))
    fig.text(LX, cy - 4, name, "head")
    fig.text(LX, cy + 20, sees, "note")
    y0 = cy + 5 - 10 * (len(against) - 1)
    for i, line in enumerate(against):
        fig.text(RX, y0 + 20 * i, line, "label")

with fig.data():
    fig.fill(Box(GX, ROWS[0][0] - 12, CELL, CELL), "neutral-soft")
    fig.outline(Box(GX, ROWS[0][0] - 12, CELL, CELL), "ink-muted", width=1)
fig.text(GX + 40, ROWS[0][0] + 5, "the loss", "label")

for i, (layer, kind, (r, c)) in enumerate(ARRAYS):
    x = GX + i * STEP
    w, h = c * CELL, r * CELL
    with fig.data():
        fig.outline(Box(x, ROWS[1][0] - 36, w, h), "gradient", width=1.5, dash="proj")
        fig.grid(x, ROWS[2][0] - 36, r, c, cell=CELL, fill=lambda a, b: "gradient-soft")
    fig.text(x, 444, kind, "code", color="gradient")
    if i % 2 == 0:
        fig.text(x, 468, layer, "code")
fig.caption("Each frame has the shape of the parameter array that it belongs to.")
fig.write()
