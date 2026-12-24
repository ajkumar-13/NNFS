"""The two trained networks and the evaluation report, for the figures of the project page.

The weights are not in the repository. Each run takes about two seconds, so the figure scripts train them again, and stop
if the result is not the documented one.
"""
import contextlib
import io
import re
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(next(p / "series-standard" / "tools" for p in PROJECT.parents
                         if (p / "series-standard" / "tools" / "figkit.py").exists())),
                str(PROJECT / "src"), str(PROJECT / "scripts")]
from binary_classifier.train import train  # noqa: E402
from draw_boundary import runs_of_ones  # noqa: E402, F401

REPORT = (PROJECT / "docs" / "EVALUATION.md").read_text(encoding="utf-8")


def run(init: str):
    """The network trained from seed 0 with this start, and its test points with their labels."""
    with contextlib.redirect_stdout(io.StringIO()):
        result = train(init=init, weights_path=None)
    assert f"rounded sha256 {result.model.rounded_fingerprint()}" in REPORT, "not a documented run"
    return result.model, result.split[2], result.split[3]


def reports():
    """The outputs of scripts/how_good.py in the report: {(init, noise): {set: (line, network, best) in percent}}."""
    found = {}
    for block in re.findall(r"^\S+\.npz: init .*?(?=^```)", REPORT, re.M | re.S):
        init, noise = re.search(r"init (\w+), noise ([\d.]+)", block).groups()
        rows = re.findall(r"^(training|test|new) .*$", block, re.M)
        assert rows == ["training", "test", "new"], rows
        found[init, float(noise)] = {
            line.split()[0]: tuple(float(v) for v in re.findall(r"\(([\d.]+) %\)", line))
            for line in block.splitlines() if re.match(r"(training|test|new) ", line)}
    return found


def points(fig, X, Y, xy, labels, r: float = 4):
    """Circles for class 0 and squares for class 1, each class in one path."""
    xs, ys = X(xy[:, 0].astype(float)), Y(xy[:, 1].astype(float))
    zero = labels == 0
    fig._path("".join(f"M{x - r:.1f} {y:.1f}a{r} {r} 0 1 0 {2 * r} 0a{r} {r} 0 1 0 -{2 * r} 0z"
                      for x, y in zip(xs[zero], ys[zero], strict=True)), fig._cls("f", "orange"))
    h = r * 0.9
    fig._path("".join(f"M{x - h:.1f} {y - h:.1f}h{2 * h:g}v{2 * h:g}h-{2 * h:g}z"
                      for x, y in zip(xs[~zero], ys[~zero], strict=True)), fig._cls("f", "blue"))
