"""Case "the bitter soup", figure 1 (hero): the way of a pumpkin from the camera to one of three crates.

Writes diagrams/01-sorting-table.svg. The case is invented, so the figure measures nothing.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
KIT = next(p / "series-standard" / "tools" for p in Path(__file__).resolve().parents
           if (p / "series-standard" / "tools" / "figkit.py").exists())
sys.path.insert(0, str(KIT))
from figkit import Box, Figure  # noqa: E402

fig = Figure(
    "01-sorting-table", "From the field to the crate",
    "From left to right: a pumpkin lies under a camera, which gives two numbers, size and bumps. An arrow leads to the network, "
    "which names one of three kinds. Three arrows lead on to three crates, for soup pumpkins, carving pumpkins and ornamental "
    "gourds. An arrow leads from the soup crate to the farm kitchen. Under the network hangs a display that says: best loss 0.0572.",
    subtitle="One camera, one small network, three crates", height=540, data_w=True)

fig.card(40, 232, 184, 112, heading="Camera", lines=["size", "bumps"], style="note", color="purple")
with fig.data():
    fig.ellipse(132, 176, 52, 36, "orange", edge="base", fill=True, width=1.5)
    fig.ellipse(132, 176, 24, 36, "orange", edge="base", fill=False, width=1.5)
fig.card(280, 232, 184, 112, heading="Network", lines=["names the kind"], style="note", color="blue")
fig.card(280, 392, 184, 80, heading="Display", lines=["Best loss: 0.0572"], style="note", color="blue")
fig.arrow((224, 288), (280, 288))
fig.edge((372, 344), (372, 392), color="ink-muted", width=1.5)

for y, name, colour in ((128, "Soup pumpkins", "orange"), (248, "Carving pumpkins", "orange"), (368, "Ornamental gourds", "green")):
    fig.card(544, y, 184, 80, heading=name, lines=["crate"], style="note", color=colour)
fig.arrow((464, 288), (544, 168), via=((504, 288), (504, 168)))
fig.arrow((464, 288), (544, 288))
fig.arrow((464, 288), (544, 408), via=((504, 288), (504, 408)))
fig.card(784, 128, 144, 80, heading="Kitchen", lines=["pumpkin soup"], style="note", color="purple")
fig.arrow((728, 168), (784, 168))
fig.caption("Ornamental gourds are pretty, and nobody should eat them.")
fig.write()
