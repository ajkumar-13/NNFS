"""Case "the deckchairs in the apple tree", figure 1 (hero): the meadow with its mast, and the way of the readings to the answer.

Writes diagrams/01-meadow-and-network.svg. The case is invented, so the figure measures nothing.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
KIT = next(p / "series-standard" / "tools" for p in Path(__file__).resolve().parents
           if (p / "series-standard" / "tools" / "figkit.py").exists())
sys.path.insert(0, str(KIT))
from figkit import Box, Figure  # noqa: E402

fig = Figure(
    "01-meadow-and-network", "From the meadow to the answer",
    "On the left a meadow seen from above, with a film screen at the top, two rows of deckchairs in front of it, an apple tree and "
    "a barn at the sides, and a weather mast at the bottom. On the right, an arrow leads from the mast to a card for the network with "
    "its twelve numbers, and from there to a card for the answer: outside, barn or no film. A fourth card, the evening book, points "
    "at the network as well.",
    subtitle="Where will tonight's film be shown?", height=540, data_w=True)

fig.fill(Box(40, 120, 344, 336), "green-soft")
fig.fill(Box(56, 232, 72, 104), "orange-soft")
fig.text(92, 288, "barn", "note", anchor="middle")
with fig.data():
    fig.polygon([(136, 164), (288, 164), (288, 172), (136, 172)], "blue", edge="base")
    for y in (224, 256):
        for x in (160, 186, 212, 238, 264):
            fig.marker(x, y, "square", "orange", size=12)
    fig.ellipse(336, 288, 32, 32, "green", edge="base", fill=True, width=1.5)
    fig.marker(212, 400, "square", "purple", size=16)
fig.text(212, 152, "screen", "note", anchor="middle")
fig.text(212, 288, "deckchairs", "note", anchor="middle")
fig.text(336, 344, "apple tree", "note", anchor="middle")
fig.text(212, 432, "weather mast", "note", anchor="middle")

W, H = 216, 104
fig.card(440, 352, W, H, heading="Weather mast", lines=["wind, rain and cold,", "each from 0 to 1"], style="note", color="purple")
fig.card(712, 352, W, H, heading="Network", lines=["one dense layer,", "twelve numbers"], style="note", color="blue")
fig.card(712, 120, W, H, heading="Answer", lines=["outside, barn", "or no film"], style="note", color="green")
fig.card(440, 120, W, H, heading="Evening book", lines=["readings, and what", "was right"], style="note", color="orange")
fig.arrow((224, 400), (440, 400))
fig.arrow((656, 404), (712, 404))
fig.arrow((820, 352), (820, 224))
fig.arrow((548, 224), (760, 352), via=((548, 288), (760, 288)))
fig.caption("The network answers from the readings, and learns from the book.")
fig.write()
