"""Helpers shared by the test modules: IDX bytes, finite differences, the fixture record."""

import gzip
import struct
import tempfile
from pathlib import Path

import numpy as np

import make_test_fixture
from fashion_mnist.data import FASHION_MNIST_FILES, DatasetFile, sha256_of

# Unpacked sizes and checksums, printed by scripts/make_test_fixture.py. The gzip files themselves
# may differ between two versions of zlib, so their record is made when they are written.
FIXTURE_CONTENT = {
    "train-images-idx3-ubyte.gz": (
        9424,
        "fb5d0d6a040a6d1210374c66f4fa9095ba50d7bcdf16677515e17a042c66f097",
    ),
    "train-labels-idx1-ubyte.gz": (
        20,
        "1261729b04d565a71fee58ebae4fc23baa1fea3f5ae11af4aad9fd8ec3eab74c",
    ),
    "t10k-images-idx3-ubyte.gz": (
        4720,
        "6f2b736a6321b6d5bbf474cb9db8eb8a60138dac8e1aaa5dfb73fddcf6f9615d",
    ),
    "t10k-labels-idx1-ubyte.gz": (
        14,
        "e2919db161f36bbc4ca05e541a57a9815272ff3e4ccb4e33643d620a8ee03f95",
    ),
}

_temporary = tempfile.TemporaryDirectory(prefix="fashion-mnist-")  # removed at exit
FIXTURE_DIR = Path(_temporary.name)
make_test_fixture.write(FIXTURE_DIR)
FIXTURE_FILES = {
    key: DatasetFile(
        spec.name, (FIXTURE_DIR / spec.name).stat().st_size, sha256_of(FIXTURE_DIR / spec.name)
    )
    for key, spec in FASHION_MNIST_FILES.items()
}
FIXTURE_TRAIN = 12
FIXTURE_TEST = 6


def fixture_pixel(image: int, row: int, col: int, test: bool = False) -> int:
    """The byte the fixture holds at one pixel (see scripts/make_test_fixture.py)."""
    return (37 * (image + (100 if test else 0)) + 7 * row + 13 * col) % 256


def numerical_gradient(function, array, step=1e-6):
    """Central differences of a scalar ``function()`` with respect to every entry of ``array``."""
    gradient = np.zeros_like(array)
    for index in np.ndindex(array.shape):
        original = array[index]
        array[index] = original + step
        upper = function()
        array[index] = original - step
        lower = function()
        array[index] = original
        gradient[index] = (upper - lower) / (2 * step)
    return gradient


def generator_state():
    """The full state of NumPy's global generator, in a form that compares with ``==``."""
    name, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    return name, keys.tobytes(), position, has_gauss, cached_gaussian


def image_bytes(pixels, magic=2051, count=None, rows=None, cols=None):
    """An IDX image file for a ``(count, rows, cols)`` array; the header fields can be falsified."""
    pixels = np.asarray(pixels, dtype=np.uint8)
    header = struct.pack(
        ">IIII",
        magic,
        pixels.shape[0] if count is None else count,
        pixels.shape[1] if rows is None else rows,
        pixels.shape[2] if cols is None else cols,
    )
    return header + pixels.tobytes()


def label_bytes(labels, magic=2049, count=None):
    """An IDX label file for a vector of labels; the header fields can be falsified."""
    labels = np.asarray(labels, dtype=np.uint8)
    return struct.pack(">II", magic, len(labels) if count is None else count) + labels.tobytes()


def write_dataset(directory, train_images, train_labels, test_images, test_labels):
    """Write four gzip IDX files under the real names and return their file record."""
    contents = {
        "train_images": ("train-images-idx3-ubyte.gz", image_bytes(train_images)),
        "train_labels": ("train-labels-idx1-ubyte.gz", label_bytes(train_labels)),
        "test_images": ("t10k-images-idx3-ubyte.gz", image_bytes(test_images)),
        "test_labels": ("t10k-labels-idx1-ubyte.gz", label_bytes(test_labels)),
    }
    files = {}
    for key, (name, raw) in contents.items():
        path = Path(directory) / name
        path.write_bytes(gzip.compress(raw, mtime=0))
        files[key] = DatasetFile(name, path.stat().st_size, sha256_of(path))
    return files
