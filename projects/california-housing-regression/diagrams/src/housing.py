"""The data and the documented network, for the figures of the project page.

The archive comes from the project's data cache, which scripts/download_california_housing.py fills, and the weights from
the documented training run (python -m california_housing_regression.train). Neither is in the repository.
"""
import re
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(next(p / "series-standard" / "tools" for p in PROJECT.parents
                         if (p / "series-standard" / "tools" / "figkit.py").exists())),
                str(PROJECT / "src"), str(PROJECT / "scripts")]
from california_housing_regression.data import COLUMNS, load_california_housing, load_table  # noqa: E402
from california_housing_regression.evaluate import to_dollars  # noqa: E402
from california_housing_regression.model import Network  # noqa: E402

REPORT = (PROJECT / "docs" / "EVALUATION.md").read_text(encoding="utf-8")


def table():
    """The nine columns of the file by name."""
    values = load_table(PROJECT / "cal_housing_cache")
    return {name: values[:, k] for k, name in enumerate(COLUMNS)}


def test_fold():
    """Published and predicted values of the 4,128 tested block groups, from the documented weights."""
    network = Network()
    scaler = network.load(PROJECT / "cal_housing_weights.npz")
    documented = re.search(r"rounded sha256 ([0-9a-f]{64})", REPORT).group(1)
    assert network.rounded_fingerprint() == documented, "not the documented run"
    housing = load_california_housing(PROJECT / "cal_housing_cache")
    return housing.value_test, to_dollars(network.predict(housing.X_test), scaler)


def dots(fig, xs, ys, side: float, color: str):
    """Many small squares in one path, centred on the points."""
    h = side / 2
    corners = dict.fromkeys(f"M{x - h:.1f} {y - h:.1f}" for x, y in zip(xs, ys, strict=True))    # each place once
    fig._path("".join(f"{corner}h{side:g}v{side:g}h-{side:g}z" for corner in corners), fig._cls("f", color))


def side_by_side(latitude, longitude):
    """Group numbers of every block group, dealt singly and in whole squares, as scripts/new_places.py deals them."""
    import new_places
    return (new_places.deal_singly(len(latitude)),
            new_places.deal_squares(np.asarray(latitude), np.asarray(longitude), new_places.SIDE_DEGREES))
