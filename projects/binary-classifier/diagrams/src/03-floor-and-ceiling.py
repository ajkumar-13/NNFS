"""Project binary-classifier, figure 3: three networks between the straight line and the best possible rule.

Writes diagrams/03-floor-and-ceiling.svg. The numbers are those of scripts/how_good.py in docs/EVALUATION.md, on new points.
"""
from moons import reports

from figkit import Box, Figure

found = reports()
ROWS = [("Too small first weights", "174 of 200 in the test", found["small", 0.1]["new"]),
        ("Suitable first weights", "200 of 200 in the test", found["he", 0.1]["new"]),
        ("The same, more noise", "192 of 200 in the test", found["he", 0.2]["new"])]
fig = Figure(
    "03-floor-and-ceiling", "How much of the way?",
    "Three rows, each a band from the score of the straight line to that of the best possible rule, with the network as "
    "a dot, in percent of 100,000 new points. "
    + "; ".join(f"{name}: line {a:.1f}, network {b:.1f}, best rule {c:.1f}" for name, _, (a, b, c) in ROWS) + ".",
    subtitle="Right answers on 100,000 new points, in percent. The band reaches from the line to the best possible rule.",
    height=540)
plot = Box(256, 144, 600, 320)
X = lambda v: plot.x + plot.w * (v - 86) / 14  # noqa: E731
with fig.data():
    for t in range(86, 101, 2):
        fig._path(f"M{X(t):g},{plot.y}V{plot.bottom}", "gridline")
        fig.text(X(t), plot.bottom + 20, f"{t}", "tick", anchor="middle", snap=False)
for k, (name, test, (floor, network, ceiling)) in enumerate(ROWS):
    y = plot.y + 48 + 108 * k
    fig.text(48, y, name, "label")
    fig.text(48, y + 20, test, "note")
    with fig.data():
        fig.fill(Box(X(floor), y - 8, X(ceiling) - X(floor), 24), "green-soft", fit=False)
        for v in (floor, ceiling):
            fig._path(f"M{X(v):.1f},{y - 16}V{y + 24}", f"{fig._cls('s', 'green')} {fig._w(2.5)} nofill")
        fig.marker(X(network), y + 4, "circle", "blue", 16)
        fig.text(X(floor) - 8, y + 40, f"line {floor:.1f}", "note", snap=False)
        fig.text(X(ceiling) + 8, y + 40, f"best {ceiling:.1f}", "note", anchor="end", snap=False)
        fig.text(X(network), y - 24, f"network {network:.1f}", "value", color="blue",
                 anchor="start" if network < 90 else "end", snap=False)
fig.write()
