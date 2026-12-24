"""Move every test digit by a few pixels and count what the trained network still reads.

    uv run --no-dev python scripts/moved_digits.py
    uv run --no-dev python scripts/moved_digits.py --weights seed7.npz

The digits move right, left, down and up, and black paper comes in from the other side. The last
line turns every picture into dark ink on light paper, and says how many of the answers a limit of
90 percent on the network's confidence would stop. Train first, because the script reads the weights
file.
"""

import argparse
import sys

import numpy as np

from mnist_from_scratch import make_output_safe
from mnist_from_scratch.data import DEFAULT_DATA_DIR, DataError, load_test_set
from mnist_from_scratch.model import Network, WeightsError
from mnist_from_scratch.train import DEFAULT_WEIGHTS

SIDE = 28
MOST = 6
LIMIT = 0.9


def move(images: np.ndarray, down: int, right: int) -> np.ndarray:
    """Images of shape ``(N, 28, 28)`` moved by whole pixels; what leaves the picture is lost."""
    moved = np.zeros_like(images)
    moved[:, max(down, 0) : SIDE + min(down, 0), max(right, 0) : SIDE + min(right, 0)] = images[
        :, max(-down, 0) : SIDE + min(-down, 0), max(-right, 0) : SIDE + min(-right, 0)
    ]
    return moved


def count_correct(network: Network, images: np.ndarray, y: np.ndarray) -> int:
    with np.errstate(over="ignore", invalid="ignore"):
        network.forward(images.reshape(len(images), -1), y, training=False)
    if network.overflowed():
        raise WeightsError("the weights are too large to compute with")
    return int(np.sum(network.predictions() == y))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score the network on moved test digits.")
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
    images = X.reshape(-1, SIDE, SIDE)
    count_correct(network, images, y)  # an unusable file is refused before the first line

    print(f"correct out of {len(y):,} test digits")
    print("pixels   right    left    down      up   mean, percent")
    for k in range(MOST + 1):
        counts = [
            count_correct(network, move(images, down, right), y)
            for down, right in ((0, k), (0, -k), (k, 0), (-k, 0))
        ]
        percent = 100 * sum(counts) / (4 * len(y))
        print(f"{k:>6}  " + " ".join(f"{count:>7}" for count in counts) + f"   {percent:.1f}")
    dark = count_correct(network, 1 - images, y)
    sure = network.loss_activation.output.max(axis=1)
    print(
        f"dark ink on light paper: {dark} correct, {100 * sure.mean():.0f} percent sure on "
        f"average, {100 * np.mean(sure < LIMIT):.1f} percent of the answers below {LIMIT}"
    )


if __name__ == "__main__":
    sys.exit(main())
