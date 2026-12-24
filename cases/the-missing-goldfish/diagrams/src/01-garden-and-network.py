"""Case "the missing goldfish", figure 1 (hero): the garden with its two microphones, and the way of their readings to the report.

Writes diagrams/01-garden-and-network.svg. The case is invented, so the figure measures nothing.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
KIT = next(p / "series-standard" / "tools" for p in Path(__file__).resolve().parents
           if (p / "series-standard" / "tools" / "figkit.py").exists())
sys.path.insert(0, str(KIT))
from figkit import Box, Figure  # noqa: E402

fig = Figure(
    "01-garden-and-network", "From the garden to the morning report",
    "On the left the garden of an inn, seen from above: a brook along the top, a pond with goldfish in the middle and a gravel "
    "terrace at the bottom. One microphone stands at the brook, and one on the terrace. On the right, arrows lead from both "
    "microphones to the first layer, which serves both. Its two outputs are added, and the second layer names the visitor in the report.",
    subtitle="Two microphones listen. Who was at the pond?", height=540, data_w=True)

fig.fill(Box(40, 120, 344, 320), "green-soft")
fig.fill(Box(40, 144, 344, 48), "blue-soft")
fig.fill(Box(40, 368, 344, 72), "orange-soft")
fig.text(64, 174, "brook", "note")
fig.text(64, 410, "gravel terrace", "note")
with fig.data():
    fig.ellipse(168, 280, 88, 48, "blue", edge="base", fill=True, width=1.5)
    for x, y in ((128, 272), (168, 296), (204, 264)):
        fig.marker(x, y, "circle", "orange", size=12)
    fig.marker(328, 168, "square", "purple", size=16)
    fig.marker(328, 404, "square", "purple", size=16)
fig.text(168, 352, "pond", "note", anchor="middle")

W, H = 216, 104
fig.card(440, 120, W, H, heading="Brook microphone", lines=["four readings", "per night"], style="note", color="purple")
fig.card(440, 352, W, H, heading="Terrace microphone", lines=["four readings", "per night"], style="note", color="purple")
fig.card(712, 120, W, H, heading="First layer", lines=["the same one", "for both microphones"], style="note", color="blue")
fig.card(712, 248, W, 88, heading="Add", lines=["both outputs"], style="note", color="blue")
fig.card(712, 360, W, H, heading="Second layer", lines=["names the visitor", "in the report"], style="note", color="green")
fig.arrow((344, 168), (440, 168))
fig.arrow((344, 404), (440, 404))
fig.arrow((656, 156), (712, 156))
fig.arrow((656, 404), (712, 196), via=((684, 404), (684, 196)))
fig.arrow((820, 224), (820, 248))
fig.arrow((820, 336), (820, 360))
fig.caption("The two microphones are alike, so the program gives both to the same layer.")
fig.write()
