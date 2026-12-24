"""The network: three dense layers assembled from the series' classes, and its weights file.

    input (784) -> Dense(784, 128) -> ReLU -> Dropout(0.1)
                -> Dense(128, 128) -> ReLU -> Dropout(0.1)
                -> Dense(128, 10)  -> softmax and categorical cross-entropy

The two hidden layers carry an L2 penalty of 5e-4 on their weights; the output layer and all biases
carry none. That is the documented baseline, and the defaults of :class:`Network` are that
baseline. The constructor takes other sizes only so the tests can build a small network.
"""

from __future__ import annotations

import hashlib
import os
import struct
import time
import warnings
import zipfile
import zlib
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

import numpy as np
from numpy.lib import format as npy_format

from mnist_from_scratch.nn import (
    Activation_ReLU,
    Activation_Softmax_Loss_CategoricalCrossentropy,
    Layer_Dense,
    Layer_Dropout,
    regularization_loss,
)

N_INPUTS = 784
N_HIDDEN = 128
N_CLASSES = 10
L2_STRENGTH = 5e-4
DROPOUT_RATE = 0.1
ROUNDED_DECIMALS = 8
# Limits for one array in a weights file: the widest floating-point type NumPy has, and a header.
MAX_BYTES_PER_VALUE = 16
MAX_HEADER_BYTES = 16_384
# How long a finished file waits for a reader or another run to let go of its place.
REPLACE_SECONDS = 10.0
# What Python's archive reader and NumPy raise on a damaged or crafted file.
UNREADABLE = (
    zipfile.BadZipFile,
    zlib.error,
    struct.error,
    EOFError,
    MemoryError,
    OSError,
    RuntimeError,
    ValueError,
)

WEIGHT_KEYS = (
    "dense1_weights",
    "dense1_biases",
    "dense2_weights",
    "dense2_biases",
    "dense3_weights",
    "dense3_biases",
)


class WeightsError(Exception):
    """The weights file is missing, unreadable, unfit for this network, or cannot be written."""


class Network:
    """The 784-128-128-10 classifier.

    Layers are built in the order dense1, dense2, dense3, and each draws its initial weights from
    NumPy's global generator, so the order is part of a seeded run.
    """

    def __init__(
        self,
        n_inputs: int = N_INPUTS,
        n_hidden: int = N_HIDDEN,
        n_classes: int = N_CLASSES,
        l2: float = L2_STRENGTH,
        dropout_rate: float = DROPOUT_RATE,
    ):
        self.dense1 = Layer_Dense(n_inputs, n_hidden, weight_regularizer_l2=l2)
        self.activation1 = Activation_ReLU()
        self.dropout1 = Layer_Dropout(dropout_rate)

        self.dense2 = Layer_Dense(n_hidden, n_hidden, weight_regularizer_l2=l2)
        self.activation2 = Activation_ReLU()
        self.dropout2 = Layer_Dropout(dropout_rate)

        self.dense3 = Layer_Dense(n_hidden, n_classes)
        self.loss_activation = Activation_Softmax_Loss_CategoricalCrossentropy()

    @property
    def dense_layers(self) -> tuple[Layer_Dense, Layer_Dense, Layer_Dense]:
        """The layers that hold parameters, in the order the optimiser updates them."""
        return (self.dense1, self.dense2, self.dense3)

    @property
    def n_inputs(self) -> int:
        return self.dense1.weights.shape[0]

    @property
    def n_classes(self) -> int:
        return self.dense3.weights.shape[1]

    def parameter_count(self) -> int:
        return sum(layer.weights.size + layer.biases.size for layer in self.dense_layers)

    def forward(self, X: np.ndarray, y: np.ndarray, training: bool) -> float:
        """Run the forward pass and return the data loss (mean cross-entropy, no penalty).

        The class probabilities are left in ``self.loss_activation.output``. Dropout is active only
        when ``training`` is true.
        """
        self.dense1.forward(X)
        self.activation1.forward(self.dense1.output)
        self.dropout1.forward(self.activation1.output, training=training)

        self.dense2.forward(self.dropout1.output)
        self.activation2.forward(self.dense2.output)
        self.dropout2.forward(self.activation2.output, training=training)

        self.dense3.forward(self.dropout2.output)
        return self.loss_activation.forward(self.dense3.output, y)

    def regularization_loss(self) -> float:
        """The L2 penalty summed over the dense layers."""
        return (
            regularization_loss(self.dense1)
            + regularization_loss(self.dense2)
            + regularization_loss(self.dense3)
        )

    def backward(self, y: np.ndarray) -> None:
        """Backpropagate from the probabilities of the last training forward pass."""
        self.loss_activation.backward(self.loss_activation.output, y)
        self.dense3.backward(self.loss_activation.dinputs)
        self.dropout2.backward(self.dense3.dinputs)
        self.activation2.backward(self.dropout2.dinputs)
        self.dense2.backward(self.activation2.dinputs)
        self.dropout1.backward(self.dense2.dinputs)
        self.activation1.backward(self.dropout1.dinputs)
        self.dense1.backward(self.activation1.dinputs)

    def predictions(self) -> np.ndarray:
        """The predicted class of every row of the last forward pass."""
        return np.argmax(self.loss_activation.output, axis=1)

    def overflowed(self) -> bool:
        """Whether the last forward pass met numbers too large for a 64-bit float.

        Weights can be finite and still so large that their products are not. Every dense layer is
        checked and not only the probabilities, because ReLU and softmax turn minus infinity into 0.
        """
        outputs = [layer.output for layer in self.dense_layers] + [self.loss_activation.output]
        return not all(np.isfinite(output).all() for output in outputs)

    def weights(self) -> dict[str, np.ndarray]:
        """The six parameter arrays under the names used in the weights file."""
        arrays = {}
        for index, layer in enumerate(self.dense_layers, start=1):
            arrays[f"dense{index}_weights"] = layer.weights
            arrays[f"dense{index}_biases"] = layer.biases
        return arrays

    def fingerprint(self) -> str:
        """SHA-256 of the six parameter arrays as 64-bit floats, in the order of the weights file.

        Two networks have the same fingerprint exactly when their parameters are equal bit for bit,
        which the weights file itself cannot show because the archive stores a timestamp.
        """
        return _digest(self.weights().values())

    def rounded_fingerprint(self) -> str:
        """The same after rounding every parameter to :data:`ROUNDED_DECIMALS` decimals.

        With another number of threads or another processor, a matrix product is computed in
        slightly different steps, and the last binary digits of the weights then differ. This
        fingerprint ignores such differences, so it can be compared between computers.
        """
        # Adding zero turns -0.0 into 0.0, which are equal numbers with different bytes.
        return _digest(np.round(a, ROUNDED_DECIMALS) + 0.0 for a in self.weights().values())

    def save(self, path: str | Path) -> None:
        """Write the six arrays to an ``.npz`` archive, replacing ``path`` only once it is whole."""
        with replacing(path) as out:
            self.write(out)

    def write(self, out: BinaryIO) -> None:
        """Write the six arrays as an ``.npz`` archive to an open file, over what it holds.

        The file is cut to its length after the writing and not before, so the space that an
        earlier call has taken on the disk is used again and never given back in between.
        """
        out.seek(0)
        np.savez(out, **self.weights())
        out.truncate()
        out.flush()

    def load(self, path: str | Path) -> None:
        """Replace the parameters with those in ``path`` after checking that they fit.

        The archive is read with ``allow_pickle=False``, so loading never executes code from the
        file. Every array must have the shape of the layer it goes into, a floating-point type, and
        finite values; the arrays are converted to 64-bit floats, the type the network trains in.
        A failed check raises :class:`WeightsError` and leaves the network as it was.
        """
        path = Path(path)
        if not path.is_file():
            raise WeightsError(
                f"the weights file {path} does not exist. Train first:\n"
                "    uv run --no-dev python -m mnist_from_scratch.train"
            )
        if path.suffix != ".npz":
            raise WeightsError(
                f"{path} is not an .npz file. Pickle checkpoints written before version 1.0.0 are "
                "not loaded, because unpickling can run code from the file. Train again:\n"
                "    uv run --no-dev python -m mnist_from_scratch.train"
            )
        expected = self.weights()
        try:
            with zipfile.ZipFile(path) as archive:
                found = sorted(archive.namelist())
                if found != sorted(f"{key}.npy" for key in WEIGHT_KEYS):
                    raise WeightsError(
                        f"{path} does not hold exactly the arrays {', '.join(WEIGHT_KEYS)}; "
                        f"it holds {', '.join(found) or 'nothing'}"
                    )
                # Sizes, shapes and types are checked before any array data is read, so a file
                # cannot make the loader allocate much more than the network's own size.
                for key in WEIGHT_KEYS:
                    _check_member(archive.getinfo(f"{key}.npy"), expected[key].size)
                    shape, dtype = _array_header(archive, f"{key}.npy")
                    if shape != expected[key].shape:
                        raise WeightsError(
                            f"{path}: {key} has shape {shape}, but this network needs "
                            f"{expected[key].shape}"
                        )
                    if dtype.kind != "f":
                        raise WeightsError(
                            f"{path}: {key} has type {dtype}, expected a floating-point type"
                        )
                loaded = {
                    key: _read_array(archive, f"{key}.npy").astype(np.float64)
                    for key in WEIGHT_KEYS
                }
        except UNREADABLE as error:
            raise WeightsError(f"{path} is not a readable weights file: {error}") from error

        for key in WEIGHT_KEYS:
            if not np.all(np.isfinite(loaded[key])):
                raise WeightsError(f"{path}: {key} contains values that are not finite")

        for index, layer in enumerate(self.dense_layers, start=1):
            layer.weights = loaded[f"dense{index}_weights"]
            layer.biases = loaded[f"dense{index}_biases"]


@contextmanager
def replacing(path: str | Path) -> Iterator[BinaryIO]:
    """Open a temporary file that takes the place of ``path`` when the block has ended well.

    The file is created before the block runs, so a folder that cannot be written to is noticed
    before the work and not after it. Its name holds the process number, so two programs that save
    to one name never write into the same file. If the block fails, the file is removed. Only a
    complete file that cannot be moved into place is kept, and the error names it.
    """
    path = Path(path)
    partial = path.with_name(f"{path.name}.{os.getpid()}.part")
    try:
        handle = open(partial, "wb")  # noqa: SIM115
    except OSError as error:
        raise WeightsError(f"cannot write to the folder {path.parent}: {error.strerror}") from error
    complete = False
    try:
        with handle:
            yield handle
        complete = True
    finally:
        if not complete:
            partial.unlink(missing_ok=True)
    try:
        _move_into_place(partial, path)
    except OSError as error:
        raise WeightsError(
            f"cannot replace {path}: {error.strerror}. The finished weights are in {partial}; "
            "rename that file so that it ends in .npz"
        ) from error
    except KeyboardInterrupt as interrupt:
        if partial.exists():
            interrupt.add_note(
                f"The finished weights are in {partial}; rename that file so that it ends in .npz"
            )
        raise


def _move_into_place(partial: Path, path: Path) -> None:
    """Rename, and try again for a while if another program has ``path`` open.

    Windows refuses to replace a file while somebody reads it or replaces it too.
    """
    deadline = time.monotonic() + REPLACE_SECONDS
    while True:
        try:
            os.replace(partial, path)
            return
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.05)


def _digest(arrays: Iterable[np.ndarray]) -> str:
    """SHA-256 over the bytes of the arrays, one after the other."""
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array, dtype="<f8").tobytes())
    return digest.hexdigest()


def _check_member(info: zipfile.ZipInfo, n_values: int) -> None:
    """Refuse an archive member that ``numpy.savez`` would not have written for this many values."""
    if info.flag_bits & 0x1:
        raise ValueError(f"{info.filename} is encrypted")
    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise ValueError(f"{info.filename} uses the unsupported compression {info.compress_type}")
    if info.file_size > n_values * MAX_BYTES_PER_VALUE + MAX_HEADER_BYTES:
        raise ValueError(f"{info.filename} is too large for its array: {info.file_size} bytes")


def _read_array(archive: zipfile.ZipFile, member: str) -> np.ndarray:
    """One array, from the archive that was checked.

    ``numpy.load`` is not used, because it decides by the first bytes of the file what the file is.
    Something placed in front of the archive would make it read that, and not what was checked.
    """
    # NumPy warns about a header written by Python 2, which is harmless.
    with archive.open(member) as handle, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return npy_format.read_array(handle, allow_pickle=False)


def _array_header(archive: zipfile.ZipFile, member: str) -> tuple[tuple[int, ...], np.dtype]:
    """The shape and type that one ``.npy`` member of an archive declares, without its data."""
    with archive.open(member) as handle:
        version = npy_format.read_magic(handle)
        if version not in ((1, 0), (2, 0)):
            raise ValueError(f"{member} uses the unsupported .npy format version {version}")
        read = (
            npy_format.read_array_header_1_0
            if version == (1, 0)
            else npy_format.read_array_header_2_0
        )
        # NumPy parses the header as Python text. A crafted one makes it fail in many ways besides
        # ValueError (TypeError, IndexError, RecursionError, SyntaxError and more), or warn about
        # the text. No list of them would be sure to be complete, so any failure counts.
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                shape, _, dtype = read(handle)
        except Exception as error:
            raise ValueError(f"{member} has an unreadable header") from error
    # True and False count as whole numbers in Python, and so pass NumPy's own check.
    if any(type(length) is not int for length in shape):
        raise ValueError(f"{member} has an unreadable header")
    return shape, dtype
