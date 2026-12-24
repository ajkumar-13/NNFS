"""One drawn digit for the figures of the project page, and the network's answer to it.

The digit is ours, not a picture from MNIST. The trained weights are not in the repository, so the answers are recorded
here and checked against the network whenever the weights file of the documented run is present.
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(next(p / "series-standard" / "tools" for p in PROJECT.parents
                         if (p / "series-standard" / "tools" / "figkit.py").exists())), str(PROJECT / "src")]
from mnist_from_scratch.model import Network  # noqa: E402

LOOP = [(14 + 4.3 * np.cos(a), 9.5 + 4.3 * np.sin(a)) for a in np.linspace(0, -2 * np.pi, 17)]
PEN = [*LOOP, (18, 14), (16.8, 19), (15.2, 23.5)]
# digit read and its probability, when the drawn 9 moves to the left by this many pixels
ANSWERS = {0: (9, "1.00"), 2: (9, "0.93"), 3: (9, "0.40"), 4: (8, "0.67")}


def nine() -> np.ndarray:
    """The digit, light on dark, 28 by 28, with its centre of mass in the middle as in MNIST."""
    y, x = np.mgrid[0:28, 0:28]
    d = np.full((28, 28), 99.0)
    for (a, b), (c, e) in zip(PEN, PEN[1:]):
        t = np.clip(((x - a) * (c - a) + (y - b) * (e - b)) / ((c - a) ** 2 + (e - b) ** 2), 0, 1)
        d = np.minimum(d, np.hypot(x - a - t * (c - a), y - b - t * (e - b)))
    ink = np.round(np.clip(1.75 - d, 0, 1), 2)
    down, right = (round(14 - (ink * axis).sum() / ink.sum()) for axis in (y, x))
    return np.roll(ink, (down, right), (0, 1))


def answer(ink: np.ndarray):
    """The ten probabilities, or None without the weights of the documented run."""
    weights = PROJECT / "mnist_weights.npz"
    if not weights.exists():
        return None
    net = Network()
    net.load(weights)
    assert net.fingerprint().startswith("a38647f981b4"), "not the documented run"
    net.forward(ink.reshape(1, -1), np.array([0]), training=False)
    return net.loss_activation.output[0]


for k, (digit, p) in ANSWERS.items():
    out = answer(np.roll(nine(), -k, 1))
    assert out is None or (int(out.argmax()), f"{out.max():.2f}") == (digit, p), (k, out)


def paint(fig, ink: np.ndarray, x: float, y: float, cell: float) -> None:
    """The picture as squares in two steps, in the house colours, which change with the theme."""
    from figkit import Box
    side = 28 * cell
    with fig.data():
        fig.fill(Box(x, y, side, side), "surface", fit=False)
        for lo, form in ((0.15, "blue-line"), (0.6, "blue")):
            path = "".join(f"M{x + c * cell:g},{y + r * cell:g}h{cell:g}v{cell:g}h{-cell:g}z"
                           for r, c in zip(*np.nonzero(ink >= lo)))
            fig._path(path, fig._cls("f", form))
        fig.outline(Box(x, y, side, side), color="rule")
