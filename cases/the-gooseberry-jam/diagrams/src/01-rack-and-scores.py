"""Case "the gooseberry jam", figure 1 (hero): the rack with its eight places, and the way of a jar to its score.

Writes diagrams/01-rack-and-scores.svg. The case is invented, so the figure measures nothing.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
KIT = next(p / "series-standard" / "tools" for p in Path(__file__).resolve().parents
           if (p / "series-standard" / "tools" / "figkit.py").exists())
sys.path.insert(0, str(KIT))
from figkit import Box, Figure  # noqa: E402

fig = Figure(
    "01-rack-and-scores", "From the rack to the scoreboard",
    "At the top a wooden rack with eight numbered places, and a jar of jam in each. Below it, three cards joined by arrows: "
    "a probe takes two readings from every jar, a network scores all eight jars in one pass, and a scoreboard shows "
    "one score for each place. The highest score wins the evening.",
    subtitle="Eight jars, eight places, one winner every evening.", height=540, data_w=True)

COLOURS = ("red", "purple", "orange", "red", "purple", "red", "orange", "green")
fig.fill(Box(40, 280, 880, 16), "orange-soft")
for i, colour in enumerate(COLOURS):
    x = 60 + 108 * i
    fig.fill(Box(x + 12, 128, 60, 16), "neutral-soft", radius=4)
    fig.outline(Box(x + 12, 128, 60, 16), "ink-muted", radius=4)
    fig.fill(Box(x + 4, 144, 76, 136), colour + "-soft", radius=8)
    fig.outline(Box(x + 4, 144, 76, 136), colour + "-line", radius=8)
    fig.text(x + 42, 216, str(i + 1), "head", anchor="middle")

W, H, Y = 240, 104, 360
fig.card(40, Y, W, H, heading="Probe", lines=["two readings per jar"], style="note", color="purple")
fig.card(360, Y, W, H, heading="Network", lines=["all eight jars in one pass"], style="note", color="blue")
fig.card(680, Y, W, H, heading="Scoreboard", lines=["one score per place"], style="note", color="green")
fig.arrow((160, 296), (160, Y))
fig.arrow((280, Y + 52), (360, Y + 52))
fig.arrow((600, Y + 52), (680, Y + 52))
fig.caption("The probe goes from jar to jar. The highest score wins the evening.")
fig.write()
