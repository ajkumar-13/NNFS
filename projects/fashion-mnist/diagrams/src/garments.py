"""Test pictures for the figures of the project page, and the network's answers to them.

The pictures come from the project's data cache, which scripts/download_fashion_mnist.py fills. The trained weights are
not in the repository, so the answers are recorded here and checked whenever the weights of the documented run are present.
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(next(p / "series-standard" / "tools" for p in PROJECT.parents
                         if (p / "series-standard" / "tools" / "figkit.py").exists())),
                str(PROJECT / "src"), str(PROJECT / "scripts")]
import how_sure  # noqa: E402
from fashion_mnist.data import CLASS_NAMES, load_test_set  # noqa: E402
from fashion_mnist.model import Network  # noqa: E402

X, Y = load_test_set(PROJECT / "fashion_mnist_cache")
# test picture: (its label, the answer, how sure in percent)
ANSWERS = {3: ("Trouser", "Trouser", "100.0"), 255: ("Pullover", "Coat", "37.3"), 1300: ("Bag", "Sandal", "99.7")}
SWAPPED = {3: ("Bag", "100.0")}
LEVELS = ((0.0, None), (0.25, "border"), (0.5, "rule"), (0.75, "ink-muted"), (1.0, "ink"))

for i, (label, _, _) in ANSWERS.items():
    assert CLASS_NAMES[Y[i]] == label, i
weights = PROJECT / "fashion_mnist_weights.npz"
if weights.exists():
    net = Network()
    net.load(weights)
    assert net.fingerprint().startswith("bb6c47c027bc"), "not the documented run"
    for i, (_, answer, sure) in ANSWERS.items():
        g, c = how_sure.answers(net, X[i:i + 1])
        assert (CLASS_NAMES[g[0]], f"{100 * c[0]:.1f}") == (answer, sure), (i, CLASS_NAMES[g[0]], c[0])
    for i, (answer, sure) in SWAPPED.items():
        g, c = how_sure.answers(net, 1 - X[i:i + 1])
        assert (CLASS_NAMES[g[0]], f"{100 * c[0]:.1f}") == (answer, sure), (i, CLASS_NAMES[g[0]], c[0])


def paint(fig, picture: np.ndarray, x: int, y: int, cell: int):
    """The picture in five grey levels, high values as ink, so that the garment stands out in both themes."""
    a = picture.reshape(28, 28)
    return fig.grid(x, y, 28, 28, cell, fill=lambda r, c: next(tok for hi, tok in LEVELS if a[r, c] <= hi + 1e-9))
