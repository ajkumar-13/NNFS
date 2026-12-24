"""Show for which homes the trained network is wrong, and by how much.

    uv run --no-dev python scripts/how_wrong.py
    uv run --no-dev python scripts/how_wrong.py --seed 1 --weights seed1.npz

The first lines count how many predictions come close. Then the test fold is cut into price bands,
twice: by the value the census published, and by the value the network predicted. Train first,
because the script reads the weights file.
"""

import argparse
import sys

import numpy as np

from california_housing_regression.data import (
    DEFAULT_DATA_DIR,
    TOP_CODE_DOLLARS,
    DataError,
    Scaler,
    load_california_housing,
)
from california_housing_regression.evaluate import (
    Metrics,
    regression_metrics,
    to_dollars,
    too_large,
)
from california_housing_regression.files import make_printing_safe
from california_housing_regression.model import Network, WeightsError
from california_housing_regression.train import DEFAULT_SEED, DEFAULT_WEIGHTS, MAX_SEED

EDGES = (0, 100_000, 150_000, 200_000, 250_000, 300_000, 400_000)
CLOSE = (25_000, 50_000, 100_000)


def bands(
    sort_by: np.ndarray, published: np.ndarray, predicted: np.ndarray
) -> list[tuple[float, float, Metrics]]:
    """For each band of ``sort_by`` with rows in it: its two edges and the errors inside."""
    rows = []
    for low, high in zip((-np.inf, *EDGES[1:]), (*EDGES[1:], np.inf), strict=True):
        inside = (sort_by >= low) & (sort_by < high)
        if inside.any():
            rows.append((low, high, regression_metrics(published[inside], predicted[inside])))
    return rows


def share_within(published: np.ndarray, predicted: np.ndarray, dollars: float) -> float:
    """The share of the predictions that are at most ``dollars`` away."""
    return float(np.mean(np.abs(predicted - published) <= dollars))


def format_bands(title: str, rows: list[tuple[float, float, Metrics]]) -> str:
    lines = [f"{title:<24}   number   mean error      RMSE"]
    for low, high, result in rows:
        if high == np.inf:
            name = f"${low:,.0f} or more"
        elif low == -np.inf:
            name = f"under ${high:,.0f}"
        else:
            name = f"${low:,.0f} to ${high:,.0f}"
        lines.append(
            f"  {name:<22} {result.n:>8,}   {result.mean_error:>+10,.0f}   {result.rmse:>7,.0f}"
        )
    return "\n".join(lines)


def predictions(network: Network, X: np.ndarray, scaler: Scaler) -> np.ndarray:
    return to_dollars(network.predict(X), scaler)


def _seed(text: str) -> int:
    value = int(text)
    if not 0 <= value <= MAX_SEED:
        raise argparse.ArgumentTypeError(f"must be between 0 and {MAX_SEED}, got {value}")
    return value


def main(argv: list[str] | None = None) -> int:
    make_printing_safe()
    parser = argparse.ArgumentParser(description="Show for which homes the network is wrong.")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="default: %(default)s")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS, help="default: %(default)s")
    parser.add_argument(
        "--seed", type=_seed, default=DEFAULT_SEED, help="the seed the weights were trained with"
    )
    args = parser.parse_args(argv)
    network = Network()
    try:
        stored = network.load(args.weights)
        housing = load_california_housing(args.data_dir, seed=args.seed)
    except (DataError, WeightsError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if not stored.matches(housing.scaler):
        print(f"error: {args.weights} was trained with another seed; use --seed", file=sys.stderr)
        return 1
    published = housing.value_test
    if too_large(network, housing.X_test, housing.scaler):
        print(
            f"error: the weights in {args.weights} are too large to compute with", file=sys.stderr
        )
        return 1

    predicted = predictions(network, housing.X_test, housing.scaler)
    for dollars in CLOSE:
        share = 100 * share_within(published, predicted, dollars)
        print(f"at most {dollars:>7,} dollars away: {share:4.1f}% of {len(published):,}")
    print()
    print(format_bands("by published value", bands(published, published, predicted)))
    print()
    print(format_bands("by predicted value", bands(predicted, published, predicted)))
    print()
    at_cap = published >= TOP_CODE_DOLLARS
    above = predicted > TOP_CODE_DOLLARS
    print(
        f"recorded at the cap of ${TOP_CODE_DOLLARS:,}: {int(at_cap.sum())}; "
        f"predicted above it: {int(above.sum())}, of which {int((at_cap & above).sum())} are at it"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
