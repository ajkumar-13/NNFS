"""Project mnist-from-scratch, figure 1 (hero): the whole network, from the picture to ten scores.

Writes diagrams/01-from-pixels-to-a-digit.svg. The sizes are read from the released network.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from digit import ANSWERS, answer, nine, paint  # noqa: E402
from figkit import Box, Figure  # noqa: E402
from mnist_from_scratch.model import Network  # noqa: E402

net = Network()
sizes = [layer.weights.size + layer.biases.size for layer in net.dense_layers]
assert sizes == [100_480, 16_512, 1_290] and net.parameter_count() == 118_282
out = answer(nine())
assert ANSWERS[0] == (9, "1.00") and (out is None or sorted(out)[-2] < 0.005)

fig = Figure(
    "01-from-pixels-to-a-digit", "From 784 pixels to one digit",
    "A drawn digit 9 of 28 by 28 pixels. An arrow leads through three boxes joined by arrows: first layer, 784 to 128, "
    "100,480 parameters; second layer, 128 to 128, 16,512 parameters; output layer, 128 to 10, 1,290 parameters. On the right the ten "
    "digits with a bar each: the bar of the 9 is full, 1.00, and the others are empty.",
    subtitle="118,282 parameters in three dense layers, trained on 60,000 other people's digits.", height=540)
paint(fig, nine(), 40, 168, 8)
fig.text(40, 144, "28 × 28 pixels", "head")
fig.text(40, 420, "a row of 784 numbers", "note")
boxes = [Box(x, 208, 128, 144) for x in (312, 472, 632)]
for b, head, a, z, n in zip(boxes, ("first layer", "second layer", "output layer"), (784, 128, 128), (128, 128, 10), sizes):
    fig.card(b.x, b.y, b.w, b.h, color="blue")
    fig.text(b.cx, b.y + 32, head, "head", anchor="middle")
    fig.text(b.cx, b.y + 64, f"{a} → {z}", "label", anchor="middle")
    fig.text(b.cx, b.y + 100, f"{n:,}", "value", anchor="middle")
    fig.text(b.cx, b.y + 120, "parameters", "note", anchor="middle")
fig.arrow((264, 280), (312, 280))
fig.chain(boxes)
fig.arrow((760, 280), (800, 280))
fig.text(808, 144, "ten scores", "head")
for d in range(10):
    y = 160 + 24 * d
    fig.text(816, y + 16, str(d), "value" if d == 9 else "note")
    fig.outline(Box(840, y + 4, 80, 16), color="rule")
    if d == ANSWERS[0][0]:
        with fig.data():
            fig.fill(Box(840, y + 4, 80, 16), "green", fit=False)
fig.caption("In training, each hidden layer also drops a tenth of its neurons.")
fig.write()
