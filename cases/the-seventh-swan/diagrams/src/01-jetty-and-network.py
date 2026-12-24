"""Case "the seventh swan", figure 1 (hero): the swan boat, and the way from the scale to the slip.

Writes diagrams/01-jetty-and-network.svg. The case is invented, so the figure measures nothing.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
KIT = next(p / "series-standard" / "tools" for p in Path(__file__).resolve().parents
           if (p / "series-standard" / "tools" / "figkit.py").exists())
sys.path.insert(0, str(KIT))
from figkit import Box, Figure  # noqa: E402

fig = Figure(
    "01-jetty-and-network", "From the scale to the jacket",
    "On the left the seventh swan, a pedal boat with a golden crown, floats on the lake, above a shelf with life jackets in sizes 1 to 9. "
    "On the right, four steps lead to a life jacket: the scale and the height rod give two readings for each person, the program takes the "
    "whole group at once, a network of two layers with two neurons and one neuron follows, and a slip names one size for each person.",
    subtitle="Two readings go in for each person, and one size comes out.", height=540, data_w=True)

def smooth(pts, n=10):
    """A closed smooth curve through the points (Catmull-Rom), as a list of points."""
    out, k = [], len(pts)
    for i in range(k):
        p0, p1, p2, p3 = (pts[(i + j) % k] for j in (-1, 0, 1, 2))
        for s in range(n):
            u = s / n
            out.append(tuple(round(0.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u * u
                                          + (3 * b - a - 3 * c + d) * u ** 3), 1)
                             for a, b, c, d in zip(p0, p1, p2, p3)))
    return out


# The swan boat, seen from the side.
SWAN = [(114, 192), (126, 177), (145, 180), (157, 200), (154, 224), (156, 246), (176, 250), (212, 236), (256, 240),
        (290, 250), (328, 236), (314, 274), (276, 304), (216, 312), (164, 306), (134, 278), (130, 248), (140, 222),
        (138, 206), (126, 205)]
fig.polygon([(115, 187), (90, 200), (118, 203)], color="orange", edge="base")
fig.polygon(smooth(SWAN), color="purple", edge="base", width=1.5)
fig.polygon([(122, 179), (117, 154), (128, 166), (135, 149), (140, 166), (153, 157), (147, 182)], color="orange", edge="base")
fig.marker(126, 190, color="ink", size=5)
fig.node(228, 270, r=20, label="7", color="orange")
fig.fill(Box(40, 300, 344, 44), "blue-soft")
fig.text(56, 328, "lake", "note")

fig.text(40, 380, "Life jackets in the hut", "note")
shelf = fig.strip(40, 392, 9, 32, values=[str(i) for i in range(1, 10)])

W, H = 216, 104
fig.card(440, 120, W, H, heading="Scale and rod", lines=["kilograms and", "centimetres"], style="note", color="purple")
fig.card(712, 120, W, H, heading="Program", lines=["new since Saturday,", "takes a whole group"], style="note", color="blue")
fig.card(712, 336, W, H, heading="Network", lines=["first layer: 2 neurons", "second layer: 1 neuron"], style="note", color="blue")
fig.card(440, 336, W, H, heading="Slip", lines=["one jacket size", "for each person"], style="note", color="green")
fig.arrow((656, 172), (712, 172))
fig.arrow((820, 224), (820, 336))
fig.arrow((712, 388), (656, 388))
fig.arrow((440, 408), (336, 408))
fig.caption("The counter rounds the number on the slip.")
fig.write()
