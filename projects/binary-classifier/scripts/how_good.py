"""Place a trained network between a straight line and the best possible rule.

    uv run --no-dev python scripts/how_good.py
    uv run --no-dev python scripts/how_good.py --weights small.npz

An accuracy says little until you know what a very simple rule gets, and what
nobody can beat. For two moons, both can be measured:

    straight line    a logistic regression: two weights and a bias, fitted to
                     the training points of the weights file
    best rule        asks which of the two half-circles is the likelier origin
                     of a point. It is not trained. It uses the recipe by which
                     the points were made, so no other rule can do better on
                     average.

Both are scored beside the network on the training points, on the test points,
and on new points, which cost nothing here because the data are generated. The
last lines say on how many new points the network and the line give the same
answer, and how many units of each hidden layer bend something: a ReLU that is
on for nearly all points, or off for nearly all, passes on a straight line or
nothing. Nothing is written to disk.
"""

import argparse
import sys

import numpy as np

from binary_classifier.data import make_moons
from binary_classifier.files import make_printing_safe
from binary_classifier.model import DEFAULT_WEIGHTS, WeightsError, load_weights

FRESH_POINTS = 100_000
# Far from the seeds that a person would type for training.
FRESH_SEED = 4_000_000_000
ARC_POINTS = 1_000
NEWTON_STEPS = 50
# With less noise than this, the half-circles would have to be cut into more places.
MIN_NOISE = 0.01
# A unit counts as always on, or always off, if that holds for more than 99 percent of the points.
EXCEPTIONS = 0.01


def fit_line(X, y):
    """Logistic regression by Newton's method: the weights (w_x, w_y, bias)."""
    design = np.column_stack([X, np.ones(len(X))]).astype(np.float64)
    weights = np.zeros(3)
    for _ in range(NEWTON_STEPS):
        probability = 1.0 / (1.0 + np.exp(-np.clip(design @ weights, -30.0, 30.0)))
        slope = probability * (1.0 - probability)
        # The small number on the diagonal keeps the weights finite if a line
        # happens to separate the classes completely.
        hessian = (design * slope[:, None]).T @ design + 1e-6 * np.eye(3)
        gradient = design.T @ (probability - y) + 1e-6 * weights
        weights -= np.linalg.solve(hessian, gradient)
    return weights


def line_predict(weights, X):
    """Class 1 on one side of the line, class 0 on the other."""
    return (X @ weights[:2] + weights[2] >= 0).astype(np.int64)


def best_predict(X, noise):
    """The class whose half-circle, blurred by the noise, is the likelier origin of each point.

    Every half-circle is taken as ARC_POINTS equally likely places. The
    likelihood of a point is the mean over these places of the normal density
    around them, computed with logarithms so that far points do not become 0/0.
    """
    if noise < MIN_NOISE:
        raise ValueError(f"the best rule needs a noise of at least {MIN_NOISE:g}")
    angles = (np.arange(ARC_POINTS) + 0.5) * np.pi / ARC_POINTS
    upper = np.column_stack([np.cos(angles), np.sin(angles)])
    lower = np.column_stack([1.0 - np.cos(angles), 0.5 - np.sin(angles)])
    X = np.asarray(X, dtype=np.float64)
    answers = np.empty(len(X), dtype=np.int64)
    # In pieces, so that the table of distances stays small.
    for start in range(0, len(X), 1_000):
        piece = X[start : start + 1_000]
        likelihoods = []
        for arc in (upper, lower):
            dx = piece[:, :1] - arc[:, 0]
            dy = piece[:, 1:] - arc[:, 1]
            exponent = -(dx * dx + dy * dy) / (2.0 * noise * noise)
            largest = exponent.max(axis=1, keepdims=True)
            likelihoods.append(largest[:, 0] + np.log(np.exp(exponent - largest).sum(axis=1)))
        answers[start : start + 1_000] = likelihoods[1] > likelihoods[0]
    return answers


def bending_units(model, X):
    """For each hidden layer, how many units bend something, are always on, and always off."""
    model.forward(X)
    counts = []
    for activation in (model.activation1, model.activation2):
        share = np.mean(activation.output > 0, axis=0)
        on = int(np.sum(share > 1 - EXCEPTIONS))
        off = int(np.sum(share < EXCEPTIONS))
        counts.append((len(share) - on - off, on, off))
    return counts


def compare(model, split, noise, n_fresh=FRESH_POINTS):
    """Correct answers of the three rules on the three sets of points.

    Returns (rows, same, line): rows maps a set's name to (points, line, network,
    best rule), same is the number of new points on which the network and the
    line agree.
    """
    X_train, y_train, X_test, y_test = split
    X_fresh, y_fresh = make_moons(n_fresh, noise, seed=FRESH_SEED)
    line = fit_line(X_train, y_train)
    rows = {}
    for name, X, y in (
        ("training", X_train, y_train),
        ("test", X_test, y_test),
        ("new", X_fresh, y_fresh),
    ):
        answers = (line_predict(line, X), model.predict(X), best_predict(X, noise))
        rows[name] = (len(X), *(int(np.sum(answer == y)) for answer in answers))
    # The last round of the loop was the one with the new points.
    same = int(np.sum(answers[0] == answers[1]))
    return rows, same, line


def main(argv=None):
    make_printing_safe()
    parser = argparse.ArgumentParser(
        prog="python scripts/how_good.py",
        description="Place a trained network between a straight line and the best possible rule.",
    )
    parser.add_argument(
        "--weights",
        default=DEFAULT_WEIGHTS,
        help=f"the .npz file written by training (default: {DEFAULT_WEIGHTS})",
    )
    args = parser.parse_args(argv)
    try:
        model, split, config = load_weights(args.weights)
        rows, same, _ = compare(model, split, config["noise"])
    except (WeightsError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(
        f"{args.weights}: init {config['init']}, noise {config['noise']:g}, seed {config['seed']}"
    )
    print(
        f"{'correct answers':<17}{'points':>9}{'straight line':>20}{'network':>20}{'best rule':>20}"
    )
    for name, (total, *counts) in rows.items():
        cells = "".join(f"{f'{c:,} ({100 * c / total:.2f} %)':>20}" for c in counts)
        print(f"{name:<17}{total:>9,}{cells}")
    total = rows["new"][0]
    print(f"\nnetwork and line give the same answer on {same:,} of {total:,} new points")
    print("a unit that is on, or off, for more than 99 % of the training points bends nothing:")
    for number, (bend, on, off) in enumerate(bending_units(model, split[0]), start=1):
        print(f"  hidden layer {number}: {bend:>2} units bend something, {on:>2} on, {off:>2} off")
    return 0


if __name__ == "__main__":
    sys.exit(main())
