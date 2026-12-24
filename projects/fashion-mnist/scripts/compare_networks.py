"""Compare several trained networks that differ only in their seed.

    uv run --no-dev python scripts/compare_networks.py seed0.npz seed1.npz seed2.npz

For each network, the first table names the group of answers in which its confidence is furthest
from the truth, and says how many pictures with light and dark swapped would pass a limit of 0.9.
Below it stand the pictures on which all networks agree, and the mistakes that they all make and are
all most sure of. The groups are those of how_sure.py.
"""

import argparse
import sys
from collections.abc import Sequence

import numpy as np

from fashion_mnist import make_output_safe
from fashion_mnist.data import CLASS_NAMES, DEFAULT_DATA_DIR, DataError, load_test_set
from fashion_mnist.model import Network, WeightsError
from how_sure import answers, bands

LIMIT = 0.9
MISTAKES_SHOWN = 5


def worst_band(sure: np.ndarray, right: np.ndarray) -> tuple[float, int, float]:
    """The group with the largest gap: its lower edge, its pictures, sure minus right."""
    rows = [(low, count, mean - share) for low, count, mean, share in bands(sure, right)]
    return max(rows, key=lambda row: abs(row[2]))


def shared(predicted: np.ndarray, sure: np.ndarray, y: np.ndarray) -> tuple[int, np.ndarray]:
    """How many pictures get one answer from all networks, and those where it is wrong.

    Both arrays have one row for each network. The shared mistakes are sorted by the confidence of
    the least sure network, the highest first.
    """
    agree = np.all(predicted == predicted[0], axis=0)
    wrong = np.flatnonzero(agree & (predicted[0] != y))
    order = np.argsort(-sure[:, wrong].min(axis=0), kind="stable")
    return int(agree.sum()), wrong[order]


def report(data_dir: str, paths: Sequence[str]) -> None:
    X, y = load_test_set(data_dir)
    network = Network()
    predicted, sure = [], []
    print(
        "network   right   group furthest off   pictures   sure minus right   swapped: 0.9 or more"
    )
    for number, path in enumerate(paths):
        network.load(path)
        given, confidence = answers(network, X)
        _, swapped = answers(network, 1 - X)
        low, count, gap = worst_band(confidence, given == y)
        print(
            f"{number:>7}   {int(np.sum(given == y)):>5}   {low:>10.2f} or more   {count:>8}"
            f"   {100 * gap:>+16.1f}   {100 * np.mean(swapped >= LIMIT):>19.1f}%"
        )
        predicted.append(given)
        sure.append(confidence)

    answers_given, confidences = np.array(predicted), np.array(sure)
    agreed, wrong = shared(answers_given, confidences, y)
    print(f"\nall {len(paths)} give one answer to {agreed} pictures; for {len(wrong)} it is wrong")
    print("the shared mistakes that all are most sure of:")
    for index in wrong[:MISTAKES_SHOWN]:
        print(
            f"  picture {index}: {CLASS_NAMES[y[index]]}, called {CLASS_NAMES[predicted[0][index]]}"
            f" with {100 * confidences[:, index].min():.1f}% or more"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare networks that differ in their seed.")
    parser.add_argument("weights", nargs="+", help="weights files written by the trainer")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="default: %(default)s")
    make_output_safe()
    args = parser.parse_args(argv)
    try:
        report(args.data_dir, args.weights)
    except (DataError, WeightsError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
