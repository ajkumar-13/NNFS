"""Fashion-MNIST: the series' 784-128-128-10 dense network, unchanged, on clothing images.

The classes in :mod:`fashion_mnist.nn` are the ones the series "Neural Networks from Scratch"
derives post by post, and the network in :mod:`fashion_mnist.model` is the one the series' MNIST
project trains. This package trains it on the 60,000 Fashion-MNIST training images, scores it on
the 10,000 test images, and reports the errors class by class.

    uv run --no-dev python scripts/download_fashion_mnist.py  fetch the files, check their SHA-256
    uv run --no-dev python -m fashion_mnist.train             train, write the weights
    uv run --no-dev python -m fashion_mnist.evaluate          score the saved weights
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
