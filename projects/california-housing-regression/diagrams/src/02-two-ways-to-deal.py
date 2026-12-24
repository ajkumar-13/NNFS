"""Project california-housing-regression, figure 2: the tested block groups on the map, dealt singly and in squares.

Writes diagrams/02-two-ways-to-deal.svg. Every eighth of the 20,640 block groups is drawn.
"""
import math

import numpy as np
from housing import dots, side_by_side, table

from figkit import Box, Figure

columns = table()
lat, lon = columns["latitude"], columns["longitude"]
singly, squares = side_by_side(lat, lon)
GROUP = 0
assert (singly == GROUP).sum() == (squares == GROUP).sum() == 4128
fig = Figure(
    "02-two-ways-to-deal", "Two ways to choose who is tested",
    "Two maps of California made of points, one point for every eighth neighbourhood. On the left, the tested ones are "
    "scattered evenly among those trained on. On the right, the tested ones fill whole squares of one degree, and the "
    "other squares contain none.",
    subtitle="One of the five groups. Each point is a neighbourhood, and every eighth one is drawn.", height=720)
SCALE = 50                                   # units per degree of latitude
SHRINK = math.cos(math.radians(37))
for x0, title, group in ((48, "dealt one by one", singly), (504, "dealt in whole squares", squares)):
    box = Box(x0, 144, 408, 480)
    X = lambda v, b=box: b.x + 4 + (v + 124.5) * SCALE * SHRINK  # noqa: E731
    Y = lambda v, b=box: b.bottom - 4 - (v - 32.4) * SCALE  # noqa: E731
    fig.text(x0, 120, title, "head")
    with fig.data():
        if group is squares:
            for degree in range(33, 42):
                fig._path(f"M{X(-124.5):g},{Y(degree):g}H{X(-114.2):g}", "gridline")
            for degree in range(-124, -114):
                fig._path(f"M{X(degree):g},{Y(32.5):g}V{Y(42):g}", "gridline")
        # In turns, so that neither colour hides the other where the points are dense.
        for turn in range(6):
            part = np.arange(len(lat)) % 48 == 8 * turn
            for inside, color in ((group != GROUP, "rule"), (group == GROUP, "orange")):
                dots(fig, X(lon[part & inside]), Y(lat[part & inside]), 2.4, color)
        fig.text(X(-122.75), Y(37.6), "San Francisco", "note", anchor="end", snap=False)
        fig.text(X(-118.9), Y(33.55), "Los Angeles", "note", anchor="end", snap=False)
fig.legend(48, 656, [("orange", "tested"), ("rule", "trained on")], direction="row")
fig.write()
