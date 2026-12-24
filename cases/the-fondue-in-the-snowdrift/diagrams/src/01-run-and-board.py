"""Case "the fondue in the snowdrift", figure 1 (hero): the toboggan run, and the way from the instruments to the board.

Writes diagrams/01-run-and-board.svg. The case is invented, so the figure measures nothing.
"""
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
KIT = next(p / "series-standard" / "tools" for p in Path(__file__).resolve().parents
           if (p / "series-standard" / "tools" / "figkit.py").exists())
sys.path.insert(0, str(KIT))
from figkit import Box, Figure  # noqa: E402

fig = Figure(
    "01-run-and-board", "From the mountain to the board",
    "On the left the toboggan run: it starts at the hut at the top, where the board stands, and winds down to the village. "
    "Instruments stand beside the run. On the right, an arrow leads from the instruments, with six readings every ten minutes, "
    "to the network, which learned from last winter's notes, and from there to the board with four lamps: ice, fog, wind and deer.",
    subtitle="The board stands at the start. What does it tell the riders?", height=540, data_w=True)

fig.fill(Box(40, 120, 400, 344), "blue-soft")
# The run: a sine curve from the hut (top) to the village, drawn as a ribbon of constant width.
STEPS = 120
MID = [(216 - 96 * math.cos(3 * math.pi * k / STEPS), 184 + 224 * k / STEPS) for k in range(STEPS + 1)]
LEFT, RIGHT = [], []
for k, (x, y) in enumerate(MID):
    (ax, ay), (bx, by) = MID[max(k - 1, 0)], MID[min(k + 1, STEPS)]
    n = math.hypot(bx - ax, by - ay)
    dx, dy = 9 * (by - ay) / n, -9 * (bx - ax) / n
    LEFT.append((x + dx, y + dy))
    RIGHT.append((x - dx, y - dy))
with fig.data():
    fig.polygon(LEFT + RIGHT[::-1], "green", edge="line")
    fig.marker(120, 184, "square", "orange", size=20)
    fig.marker(312, 408, "square", "green", size=20)
    fig.marker(376, 232, "circle", "purple", size=16)
fig.text(120, 160, "hut and board", "note", anchor="middle")
fig.text(312, 440, "village", "note", anchor="middle")
fig.text(376, 264, "instruments", "note", anchor="middle")

W, H = 400, 88
fig.card(520, 120, W, H, heading="Instruments", lines=["six readings, every ten minutes"], style="note", color="purple")
fig.card(520, 248, W, H, heading="Network", lines=["learned from last winter's notes"], style="note", color="blue")
fig.card(520, 376, W, H, heading="Board", lines=["four lamps: ice, fog, wind, deer"], style="note", color="orange")
fig.arrow((720, 208), (720, 248))
fig.arrow((720, 336), (720, 376))
fig.caption("Riders look at the board before they set off. If no lamp burns, they go.")
fig.write()
