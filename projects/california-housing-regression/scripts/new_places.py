"""Test the network on places it has never seen, and compare that with the usual test.

    uv run --no-dev python scripts/new_places.py
    uv run --no-dev python scripts/new_places.py --side 0.1
    uv run --no-dev python scripts/new_places.py --shift 0.5 0.5

The block groups are dealt into five groups, twice. The first time every block group is dealt by
itself, at random. The second time the map is cut into squares, and a square stays in one piece, so
most of the block groups that are tested have no close neighbours among those that are trained on;
only along the edge of a square there may be some. Each time five networks are trained, and each of
them is tested on the group it did not see. So every block group is tested exactly once.

With --shift the borders of the squares lie elsewhere, by a part of a degree to the north and to the
east. The result depends on it, so one cut of the map is not the whole answer.

The settings are those of the documented run. No weights are written.
"""

import argparse
import math
import sys
from collections.abc import Callable

import numpy as np

from california_housing_regression.data import (
    COLUMNS,
    DEFAULT_DATA_DIR,
    DataError,
    Housing,
    features_and_target,
    load_table,
    standardise_apply,
    standardise_fit,
)
from california_housing_regression.evaluate import linear_baseline, regression_metrics, to_dollars
from california_housing_regression.model import Network
from california_housing_regression.nn import Optimizer_Adam
from california_housing_regression.train import (
    DECAY,
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    LEARNING_RATE,
    fit,
)

N_GROUPS = 5
SIDE_DEGREES = 1.0  # about 111 km from south to north, and 90 km from west to east
NEIGHBOURS = 5
# One degree from west to east is shorter than one from south to north, by this factor.
SHRINK = math.cos(math.radians(37))


def deal_singly(n: int) -> np.ndarray:
    """A group number for each of ``n`` rows, at random, in groups of equal size."""
    return np.random.default_rng(0).permutation(n) % N_GROUPS


def deal_squares(
    latitude: np.ndarray, longitude: np.ndarray, side: float, shift: tuple[float, float] = (0, 0)
) -> np.ndarray:
    """A group number for each row, the same for all rows in one square of the map.

    The squares are dealt from the fullest to the emptiest, each to the smallest group so far.
    """
    # Rounding first keeps a place on a border in one square, whatever 34.3 / 0.1 is in binary.
    corners = np.floor(np.round((np.column_stack([latitude, longitude]) - shift) / side, 6))
    _, square, count = np.unique(corners, axis=0, return_inverse=True, return_counts=True)
    group_of_square = np.empty(len(count), dtype=np.int64)
    size = np.zeros(N_GROUPS, dtype=np.int64)
    for index in np.argsort(-count, kind="stable"):
        group = size.argmin()
        group_of_square[index] = group
        size[group] += count[index]
    return group_of_square[square.ravel()]


def ask_the_neighbours(
    places: np.ndarray, values: np.ndarray, asked: np.ndarray, k: int = NEIGHBOURS
) -> np.ndarray:
    """The mean value of the ``k`` nearest ``places`` for each row of ``asked``."""
    answers = np.empty(len(asked))
    for start in range(0, len(asked), 500):
        part = asked[start : start + 500]
        distance = ((part[:, None, :] - places[None, :, :]) ** 2).sum(axis=2)
        nearest = np.argpartition(distance, k - 1, axis=1)[:, :k]
        answers[start : start + 500] = values[nearest].mean(axis=1)
    return answers


def predict_without_own_group(
    table: np.ndarray, group: np.ndarray, epochs: int, log: Callable[[str], None]
) -> dict[str, np.ndarray]:
    """Predictions in dollars for every row, each made without the row's own group."""
    X, y, value = features_and_target(table)
    places = np.column_stack(
        [table[:, COLUMNS.index("latitude")], SHRINK * table[:, COLUMNS.index("longitude")]]
    )
    names = ("training mean", "least-squares line", "five nearest", "network")
    predicted = {name: np.empty(len(value)) for name in names}
    for number in range(N_GROUPS):
        train, test = group != number, group == number
        scaler = standardise_fit(X[train], y[train])
        housing = Housing(
            *standardise_apply(X[train], y[train], scaler),
            *standardise_apply(X[test], y[test], scaler),
            value_train=value[train],
            value_test=value[test],
            scaler=scaler,
            seed=0,
        )
        np.random.seed(0)
        network = Network()
        optimizer = Optimizer_Adam(learning_rate=LEARNING_RATE, decay=DECAY)
        fit(
            network,
            optimizer,
            housing.X_train,
            housing.y_train,
            epochs,
            DEFAULT_BATCH_SIZE,
            log=lambda _: None,
        )
        predicted["training mean"][test] = value[train].mean()
        predicted["least-squares line"][test] = linear_baseline(housing)
        predicted["five nearest"][test] = ask_the_neighbours(
            places[train], value[train], places[test]
        )
        predicted["network"][test] = to_dollars(network.predict(housing.X_test), scaler)
        rmse = regression_metrics(value[test], predicted["network"][test]).rmse
        log(
            f"  group {number + 1} of {N_GROUPS}: {int(test.sum()):,} block groups, "
            f"the network's RMSE is ${rmse:,.0f}"
        )
    return predicted


def _side(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not 0.01 <= value <= 2:
        raise argparse.ArgumentTypeError(f"must be between 0.01 and 2 degrees, got {text}")
    return value


def _shift(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not 0 <= value <= 2:
        raise argparse.ArgumentTypeError(f"must be between 0 and 2 degrees, got {text}")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Test the network on places it has never seen.")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="default: %(default)s")
    parser.add_argument(
        "--side", type=_side, default=SIDE_DEGREES, help="side of a square in degrees (default: 1)"
    )
    parser.add_argument(
        "--shift",
        type=_shift,
        nargs=2,
        default=(0.0, 0.0),
        metavar=("NORTH", "EAST"),
        help="move the borders of the squares, in degrees (default: 0 0)",
    )
    args = parser.parse_args(argv)
    try:
        table = load_table(args.data_dir)
    except (DataError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    value = table[:, COLUMNS.index("medianHouseValue")]
    latitude = table[:, COLUMNS.index("latitude")]
    longitude = table[:, COLUMNS.index("longitude")]
    moved = f", moved by {args.shift[0]:g} and {args.shift[1]:g}" if any(args.shift) else ""
    for title, group in (
        ("Every block group dealt by itself", deal_singly(len(table))),
        (
            f"Whole squares, side in degrees: {args.side:g}{moved}",
            deal_squares(latitude, longitude, args.side, args.shift),
        ),
    ):
        print(title)
        predicted = predict_without_own_group(table, group, DEFAULT_EPOCHS, print)
        print("                          RMSE        MAE      R^2")
        for name, prediction in predicted.items():
            result = regression_metrics(value, prediction)
            r2 = "undefined" if result.r2 is None else f"{result.r2:.4f}"
            print(f"  {name:<20} ${result.rmse:>7,.0f}   ${result.mae:>7,.0f}   {r2:>6}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
