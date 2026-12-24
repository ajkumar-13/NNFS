"""Draw the points and the decision of a trained network as a picture.

    uv run --no-dev python scripts/draw_boundary.py
    uv run --no-dev python scripts/draw_boundary.py --weights small.npz --out small.svg
    uv run --no-dev python scripts/draw_boundary.py --points training

Writes an SVG file, which every browser opens. The background is light orange
where the network answers class 0 and light blue where it answers class 1, so
the border between the two colours is the decision boundary. The points of the
test set, or those of the training set, lie on top, circles for class 0 and
squares for class 1. Every wrong answer has a red ring. An existing file is
replaced only if it is an earlier picture of this script.
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np

from binary_classifier.files import make_printing_safe, replacing, target_problem
from binary_classifier.model import DEFAULT_WEIGHTS, WeightsError, load_weights

X_RANGE = (-1.9, 2.9)
Y_RANGE = (-1.5, 2.0)
PIXELS_PER_UNIT = 200
WIDTH = round((X_RANGE[1] - X_RANGE[0]) * PIXELS_PER_UNIT)
HEIGHT = round((Y_RANGE[1] - Y_RANGE[0]) * PIXELS_PER_UNIT)
HEAD = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}">'
CELL = 4  # pixels
AREA = ("#FBE3CF", "#D3E4F3")
POINT = ("#B35900", "#1F5F99")


def answers_on_grid(model):
    """The class of the network in the middle of every cell, the top row first."""
    columns = round((X_RANGE[1] - X_RANGE[0]) * PIXELS_PER_UNIT / CELL)
    rows = round((Y_RANGE[1] - Y_RANGE[0]) * PIXELS_PER_UNIT / CELL)
    xs = X_RANGE[0] + (np.arange(columns) + 0.5) * CELL / PIXELS_PER_UNIT
    ys = Y_RANGE[1] - (np.arange(rows) + 0.5) * CELL / PIXELS_PER_UNIT
    XX, YY = np.meshgrid(xs, ys)
    return model.predict(np.column_stack([XX.ravel(), YY.ravel()])).reshape(rows, columns)


def runs_of_ones(row):
    """(start, length) of every unbroken run of ones in a row of zeros and ones."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], row, [0]])))
    return [
        (int(start), int(end - start)) for start, end in zip(edges[::2], edges[1::2], strict=True)
    ]


def picture(model, X, y, name="test"):
    """The SVG text and the number of wrong answers among the points X with labels y."""
    wrong = model.predict(X) != y
    area = "".join(
        f"M{start * CELL} {number * CELL}h{length * CELL}v{CELL}h-{length * CELL}z"
        for number, row in enumerate(answers_on_grid(model))
        for start, length in runs_of_ones(row)
    )
    parts = [
        HEAD,
        f"<title>{len(X)} {name} points, {int(wrong.sum())} of them answered wrongly</title>",
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="{AREA[0]}"/>',
        f'<path d="{area}" fill="{AREA[1]}"/>',
    ]
    for (x, y_value), label, is_wrong in zip(X, y, wrong, strict=True):
        px = (float(x) - X_RANGE[0]) * PIXELS_PER_UNIT
        py = (Y_RANGE[1] - float(y_value)) * PIXELS_PER_UNIT
        if label:
            parts.append(
                f'<rect x="{px - 5:.1f}" y="{py - 5:.1f}" width="10" height="10" '
                f'fill="{POINT[1]}"/>'
            )
        else:
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5.5" fill="{POINT[0]}"/>')
        if is_wrong:
            parts.append(
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="11" fill="none" stroke="#C00000" '
                'stroke-width="3"/>'
            )
    return "\n".join([*parts, "</svg>", ""]), int(wrong.sum())


def is_picture(path):
    """True when the file starts like a picture of this script, and so may be replaced."""
    start = re.escape(HEAD) + r"\n<title>\d+ (test|training) points, "
    with open(path, "rb") as handle:
        return re.match(start.encode(), handle.read(300)) is not None


def main(argv=None):
    make_printing_safe()
    parser = argparse.ArgumentParser(
        prog="python scripts/draw_boundary.py",
        description="Draw the points and the decision of a trained network as a picture.",
    )
    parser.add_argument(
        "--weights",
        default=DEFAULT_WEIGHTS,
        help=f"the .npz file written by training (default: {DEFAULT_WEIGHTS})",
    )
    parser.add_argument(
        "--out", default="boundary.svg", help="the .svg file to write (default: boundary.svg)"
    )
    parser.add_argument(
        "--points",
        choices=("test", "training"),
        default="test",
        help="which points to draw (default: test)",
    )
    args = parser.parse_args(argv)
    out = Path(args.out)
    if out.suffix != ".svg":
        parser.error(f"the picture's name must end in .svg, got {out}")
    problem = target_problem(out)
    if problem:
        parser.error(problem)
    try:
        if out.exists() and not is_picture(out):
            parser.error(
                f"{out} exists and is not a picture of this script; choose another name, "
                "or delete it"
            )
        model, split, _ = load_weights(args.weights)
        X, y = split[:2] if args.points == "training" else split[2:]
        text, n_wrong = picture(model, X, y, args.points)
        with replacing(out) as handle:
            handle.write(text.encode("utf-8"))
    except (WeightsError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"wrote {out}: {len(X)} {args.points} points, {n_wrong} answered wrongly")
    return 0


if __name__ == "__main__":
    sys.exit(main())
