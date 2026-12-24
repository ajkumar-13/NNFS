"""Project binary-classifier, figure 2: what the two networks answer everywhere in the plane.

Writes diagrams/02-two-borders.svg, and a copy for docs/ARCHITECTURE.md.
"""
import numpy as np
from moons import PROJECT, points, run, runs_of_ones

from figkit import Box, Figure

fig = Figure(
    "02-two-borders", "The same network, started twice",
    "Two charts of the same 200 test points in two interleaved half-circles. On the left, the border between the "
    "network's two answers is a straight, almost level line that cuts through both half-circles, and 26 points on its "
    "wrong side are ringed. On the right, the border winds between the half-circles, and no point is ringed.",
    subtitle="In the orange area the network answers circle, in the blue one square. Wrong answers have a ring.", height=540)
SCALE = 104
for x0, init, title, note in ((48, "small", "too small first weights", "174 of 200 right"),
                              (504, "he", "suitable first weights", "200 of 200 right")):
    model, xy, labels = run(init)
    box = Box(x0, 148, 408, 336)
    X = lambda v, b=box: b.cx + (v - 0.5) * SCALE  # noqa: E731
    Y = lambda v, b=box: b.cy - (v - 0.25) * SCALE  # noqa: E731
    wrong = model.predict(xy) != labels
    assert note.startswith(f"{200 - int(wrong.sum())} of"), int(wrong.sum())
    fig.text(x0, 120, title, "head")
    fig.text(box.right, 120, note, "note", anchor="end")
    # The answer in the middle of small cells, two units high; the blue ones of a row are drawn as one bar.
    columns, rows = int(box.w), int(box.h / 2)
    xs = 0.5 + (np.arange(columns) + 0.5 - box.w / 2) / SCALE
    ys = 0.25 - (2 * np.arange(rows) + 1 - box.h / 2) / SCALE
    XX, YY = np.meshgrid(xs, ys)
    answers = model.predict(np.column_stack([XX.ravel(), YY.ravel()])).reshape(rows, columns)
    with fig.data():
        fig.fill(box, "orange-soft", fit=False)
        fig._path("".join(f"M{box.x + start:g} {box.y + 2 * k:g}h{length}v2h-{length}z"
                          for k, row in enumerate(answers) for start, length in runs_of_ones(row)),
                  fig._cls("f", "blue-soft"))
        points(fig, X, Y, xy, labels, 3.2)
        for x, y in xy[wrong]:
            fig._path(f"M{X(float(x)) - 7:.1f} {Y(float(y)):.1f}a7 7 0 1 0 14 0a7 7 0 1 0 -14 0z", f"{fig._cls('s', 'red')} {fig._w(1.5)} nofill")
written = fig.write()
# The architecture document of the project shows the same figure.
copy = PROJECT / "docs" / "diagrams" / written.name
copy.parent.mkdir(exist_ok=True)
copy.write_bytes(written.read_bytes())
