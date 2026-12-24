"""MNIST from scratch: a 784-128-128-10 dense network in NumPy alone.

The classes in :mod:`mnist_from_scratch.nn` are the ones the series "Neural Networks from Scratch"
derives post by post. This package assembles them into one model, trains it on the 60,000 MNIST
training digits and scores it on the 10,000 test digits.

    uv run --no-dev python scripts/download_mnist.py       fetch the four files, check their SHA-256
    uv run --no-dev python -m mnist_from_scratch.train    train, write the weights
    uv run --no-dev python -m mnist_from_scratch.evaluate score the saved weights on the test set
"""

import io
import sys

__version__ = "1.1.1"


def make_output_safe() -> None:
    r"""Let ``print`` write ``\u043c`` for a letter that the output cannot hold.

    On Windows, output that goes to a file gets an old encoding with few letters. Without this, a
    file name with any other letter ends the program in a traceback.
    """
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="backslashreplace")
