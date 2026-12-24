"""Compare how sure the trained network is with how often it is right.

    uv run --no-dev python scripts/how_sure.py
    uv run --no-dev python scripts/how_sure.py --weights seed7.npz

How sure the network is of an answer means the largest of its ten probabilities. The first table
sorts the test pictures by it. The second one shows what is left if every answer below a limit is
handed to a person. The third asks the network about pictures of another kind. Train first, because
the script reads the weights file.
"""

import argparse
import sys

import numpy as np

from fashion_mnist import make_output_safe
from fashion_mnist.data import CLASS_NAMES, DEFAULT_DATA_DIR, DataError, load_test_set
from fashion_mnist.model import Network, WeightsError
from fashion_mnist.train import DEFAULT_WEIGHTS

SIDE = 28
EDGES = (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99)
LIMITS = (0.5, 0.7, 0.8, 0.9, 0.95, 0.99)
N_NOISE = 1000


def answers(network: Network, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The predicted class of every picture, and how sure the network is of it."""
    with np.errstate(over="ignore", invalid="ignore"):
        network.forward(X, np.zeros(len(X), dtype=np.int64), training=False)
    if network.overflowed():
        raise WeightsError("the weights are too large to compute with")
    probabilities = network.loss_activation.output
    return probabilities.argmax(axis=1), probabilities.max(axis=1)


def bands(sure: np.ndarray, right: np.ndarray) -> list[tuple[float, int, float, float]]:
    """For each band with pictures: its lower edge, their number, how sure, how often right."""
    rows = []
    for low, high in zip(EDGES, (*EDGES[1:], np.inf), strict=True):
        inside = (sure >= low) & (sure < high)
        if inside.any():
            rows.append(
                (low, int(inside.sum()), float(sure[inside].mean()), float(right[inside].mean()))
            )
    return rows


def handed_over(sure: np.ndarray, right: np.ndarray, limit: float) -> tuple[int, int]:
    """How many answers reach the limit, and how many of those are wrong."""
    kept = sure >= limit
    return int(kept.sum()), int(np.sum(kept & ~right))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare how sure the network is with the truth.")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="default: %(default)s")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS, help="default: %(default)s")
    make_output_safe()
    args = parser.parse_args(argv)
    try:
        report(args.data_dir, args.weights)
    except (DataError, WeightsError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


def report(data_dir: str, weights: str) -> None:
    network = Network()
    network.load(weights)
    X, y = load_test_set(data_dir)
    predicted, sure = answers(network, X)
    right = predicted == y

    print("sure of the answer   pictures   sure on average   right")
    for low, count, mean, share in bands(sure, right):
        print(f"{low:>8.2f} or more   {count:>10}   {100 * mean:>14.1f}%   {100 * share:>4.1f}%")

    print("\nlimit   answered   wrong   right   to a person")
    for limit in LIMITS:
        kept, wrong = handed_over(sure, right, limit)
        share = f"{100 * (kept - wrong) / kept:>5.1f}%" if kept else "     -"
        print(f"{limit:>5.2f}   {kept:>8}   {wrong:>5}  {share}   {len(y) - kept:>11}")

    images = X.reshape(-1, SIDE, SIDE)
    noise = np.random.RandomState(0).random_sample((N_NOISE, SIDE * SIDE))
    print(
        "\npictures of another kind   sure on average   0.90 or more   right   most frequent answer"
    )
    for name, pictures, truth in (
        ("upside down", images[:, ::-1].reshape(len(y), -1), y),
        ("light and dark swapped", 1 - X, y),
        ("noise", noise, None),
    ):
        predicted, sure = answers(network, pictures)
        share = f"{100 * np.mean(predicted == truth):>4.1f}%" if truth is not None else "    -"
        most = CLASS_NAMES[np.bincount(predicted, minlength=len(CLASS_NAMES)).argmax()]
        print(
            f"{name:<24}   {100 * sure.mean():>14.1f}%   {100 * np.mean(sure >= 0.9):>11.1f}%"
            f"   {share}   {most}"
        )


if __name__ == "__main__":
    sys.exit(main())
