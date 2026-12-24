"""The 2-16-16-1 network and its weights file.

Network wires the classes of binary_classifier.nn into the one network this
project trains. save_weights and load_weights write and read it as a
NumPy .npz archive of plain numeric arrays, which is loaded with pickling
switched off, so reading a weights file never runs code from the file.
"""

import hashlib
import math
import struct
import warnings
import zipfile
import zlib
from pathlib import Path

import numpy as np
from numpy.lib import format as npy_format

from binary_classifier.files import replacing, target_problem
from binary_classifier.nn import (
    Activation_ReLU,
    Activation_Sigmoid,
    Activation_Sigmoid_Loss_BinaryCrossentropy,
    Layer_Dense,
    regularization_loss,
)

LAYER_SIZES = (2, 16, 16, 1)
L2_LAMBDA = 1e-4
INIT_CHOICES = ("he", "xavier", "small")
FORMAT_VERSION = 1
DEFAULT_WEIGHTS = "moons_weights.npz"
ROUNDED_DECIMALS = 8
# The largest coordinate that a point can have: the noise is at most 1,000, and ten times that
# never happens.
MAX_COORDINATE = 10_000.0

_WEIGHT_SHAPES = {
    "dense1_weights": (2, 16),
    "dense1_biases": (1, 16),
    "dense2_weights": (16, 16),
    "dense2_biases": (1, 16),
    "dense3_weights": (16, 1),
    "dense3_biases": (1, 1),
}
_SPLIT_KEYS = ("X_train", "y_train", "X_test", "y_test")
_CONFIG_KEYS = ("format_version", "init", "noise", "n_samples", "seed", "epochs")
_TRAIN_HINT = "Train one with: uv run --no-dev python -m binary_classifier.train"
# What NumPy and Python's archive reader raise on a damaged or crafted file.
_UNREADABLE = (
    OSError,
    ValueError,
    EOFError,
    MemoryError,
    NotImplementedError,
    RuntimeError,
    struct.error,
    zipfile.BadZipFile,
    zlib.error,
)


class WeightsError(Exception):
    """A weights file is missing, unreadable, or not what this project wrote."""


class Network:
    """Dense(2, 16), ReLU, Dense(16, 16), ReLU, Dense(16, 1), sigmoid with binary cross-entropy.

    The two hidden layers carry an L2 penalty of L2_LAMBDA on their weights.
    The three dense layers draw their weights from NumPy's global generator in
    the order dense1, dense2, dense3, so np.random.seed fixes the model.
    """

    def __init__(self, init="he"):
        if init not in INIT_CHOICES:
            raise ValueError(f"init must be one of {', '.join(INIT_CHOICES)}; got {init!r}")
        self.init = init
        self.dense1 = Layer_Dense(2, 16, init=init, weight_regularizer_l2=L2_LAMBDA)
        self.activation1 = Activation_ReLU()
        self.dense2 = Layer_Dense(16, 16, init=init, weight_regularizer_l2=L2_LAMBDA)
        self.activation2 = Activation_ReLU()
        self.dense3 = Layer_Dense(16, 1, init=init)
        self.loss_activation = Activation_Sigmoid_Loss_BinaryCrossentropy()

    @property
    def dense_layers(self):
        return (self.dense1, self.dense2, self.dense3)

    def parameter_count(self):
        return sum(layer.weights.size + layer.biases.size for layer in self.dense_layers)

    def weights(self):
        """The six parameter arrays under the names used in the weights file."""
        arrays = {}
        for index, layer in enumerate(self.dense_layers, start=1):
            arrays[f"dense{index}_weights"] = layer.weights
            arrays[f"dense{index}_biases"] = layer.biases
        return arrays

    def fingerprint(self):
        """SHA-256 of the six arrays as 64-bit floats: equal exactly when all parameters are."""
        return _digest(self.weights().values())

    def rounded_fingerprint(self):
        """The same after rounding every parameter to ROUNDED_DECIMALS decimals.

        Another processor or another number of threads can change the last binary
        digits of the weights. This fingerprint ignores such differences, so it
        can be compared between computers.
        """
        # Adding zero turns -0.0 into 0.0, which are equal numbers with different bytes.
        return _digest(np.round(a, ROUNDED_DECIMALS) + 0.0 for a in self.weights().values())

    def forward(self, X):
        """Run the network on X of shape (N, 2); return the logits, shape (N, 1)."""
        self.dense1.forward(X)
        self.activation1.forward(self.dense1.output)
        self.dense2.forward(self.activation1.output)
        self.activation2.forward(self.dense2.output)
        self.dense3.forward(self.activation2.output)
        return self.dense3.output

    def data_loss(self, X, y):
        """Forward pass and mean binary cross-entropy; leaves the probabilities cached."""
        return self.loss_activation.forward(self.forward(X), y)

    def regularization_loss(self):
        return (
            regularization_loss(self.dense1)
            + regularization_loss(self.dense2)
            + regularization_loss(self.dense3)
        )

    def backward(self, y):
        """Backward pass from the probabilities cached by data_loss to every gradient."""
        self.loss_activation.backward(self.loss_activation.output, y)
        self.dense3.backward(self.loss_activation.dinputs)
        self.activation2.backward(self.dense3.dinputs)
        self.dense2.backward(self.activation2.dinputs)
        self.activation1.backward(self.dense2.dinputs)
        self.dense1.backward(self.activation1.dinputs)

    def predict_proba(self, X):
        """Probability of class 1 for each row of X, shape (N,)."""
        sigmoid = Activation_Sigmoid()
        sigmoid.forward(self.forward(X))
        return sigmoid.output.ravel()

    def predict(self, X):
        """Predicted class for each row of X: 1 where the probability is at least 0.5."""
        return (self.predict_proba(X) >= 0.5).astype(np.int64)


def _digest(arrays):
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array, dtype="<f8").tobytes())
    return digest.hexdigest()


def npz_path(path, what="weights"):
    """Return path as a Path if its name can be a .npz file of this project; else raise."""
    path = Path(path)
    if path.suffix == ".pkl":
        raise WeightsError(
            f"{path} is a pickle file, the weights format this project used before version "
            "1.0.0. Pickle files are no longer read or written, because loading one can run "
            "code. Use a name ending in .npz, and replace an old file by training again: "
            "uv run --no-dev python -m binary_classifier.train"
        )
    if path.suffix != ".npz":
        raise WeightsError(f"the {what} name must end in .npz, got {path}")
    return path


def output_path(path, what="weights"):
    """Return path as a Path if a .npz file can be written there; else raise WeightsError."""
    path = npz_path(path, what)
    if not path.parent.is_dir():
        raise WeightsError(
            f"the directory {path.parent} does not exist; create it or choose another path "
            f"for the {what}"
        )
    problem = target_problem(path)
    if problem:
        raise WeightsError(f"could not write the {what} file: {problem}")
    return path


def save_weights(path, model, split, config):
    """Write the weights, the train and test split, and the run's configuration to path.

    split is (X_train, y_train, X_test, y_test). config is a mapping with the
    keys noise, n_samples, seed, and epochs.
    """
    path = output_path(path)
    try:
        with replacing(path) as handle:
            write_weights(handle, model, split, config)
    except OSError as err:
        raise WeightsError(f"could not write the weights file {path}: {err}") from err
    return path


def write_weights(handle, model, split, config):
    """Write what save_weights writes to a binary file that is already open.

    A second call replaces the first archive in its place. So a call before the
    training reserves the space on the disk, and the trained weights, which need
    as much, will fit.
    """
    if not all(np.isfinite(array).all() for array in model.weights().values()):
        raise WeightsError("the training did not end in finite weights; nothing was written")
    X_train, y_train, X_test, y_test = split
    arrays = {
        **model.weights(),
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "format_version": np.array(FORMAT_VERSION, dtype=np.int64),
        "init": np.array(model.init),
        "noise": np.array(config["noise"], dtype=np.float64),
        "n_samples": np.array(config["n_samples"], dtype=np.int64),
        "seed": np.array(config["seed"], dtype=np.int64),
        "epochs": np.array(config["epochs"], dtype=np.int64),
    }
    handle.seek(0)
    np.savez(handle, **arrays)
    handle.truncate()
    handle.flush()


def _read_arrays(path):
    """The sixteen arrays of a weights file, each checked against its size before it is read.

    numpy.load is not used, because it decides by the first bytes of the file
    what the file is. Something placed in front of the archive would make it
    read that, and not what was checked here.
    """
    wanted = (*_WEIGHT_SHAPES, *_SPLIT_KEYS, *_CONFIG_KEYS)
    try:
        # Python warns about some kinds of damage before it raises the error for them.
        with warnings.catch_warnings(), zipfile.ZipFile(path) as archive:
            warnings.simplefilter("ignore")
            names = archive.namelist()
            missing = [key for key in wanted if f"{key}.npy" not in names]
            if missing:
                raise WeightsError(
                    f"{path} is not a weights file of this project: it lacks "
                    f"{', '.join(missing)}. {_TRAIN_HINT}"
                )
            if len(names) != len(wanted):
                raise WeightsError(
                    f"{path} is not a weights file of this project: it holds {len(names)} "
                    f"arrays, not {len(wanted)}. {_TRAIN_HINT}"
                )
            return {key: _read_array(archive, f"{key}.npy") for key in wanted}
    except _UNREADABLE as err:
        raise WeightsError(
            f"{path} cannot be read as a .npz weights file ({type(err).__name__}: {err}). "
            f"{_TRAIN_HINT}"
        ) from err


def _read_array(archive, member):
    """One array of the archive, refused if it claims more data than the file has.

    numpy.savez writes its arrays uncompressed. Demanding that means that no
    array can be larger in memory than the file is on disk.
    """
    info = archive.getinfo(member)
    if info.flag_bits & 0x1:
        raise ValueError(f"{member} is encrypted")
    if info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"{member} is compressed, which this project never writes")
    if info.file_size != info.compress_size:
        raise ValueError(f"{member} has two different sizes")
    with archive.open(member) as handle:
        version = npy_format.read_magic(handle)
        if version != (1, 0):
            raise ValueError(f"{member} uses the unsupported .npy format version {version}")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                shape, _, dtype = npy_format.read_array_header_1_0(handle)
        except ValueError:
            raise
        # NumPy parses the header as Python text, and a crafted one makes it fail
        # with nearly any exception: IndexError for an empty type, RecursionError
        # for a thousand brackets. Whatever it is, the header cannot be read.
        except Exception as err:
            raise ValueError(f"{member} has an unreadable header") from err
        # True and False count as whole numbers in Python, and so pass NumPy's own check.
        if any(type(length) is not int or length < 0 for length in shape):
            raise ValueError(f"{member} has an unreadable header")
        if dtype.hasobject:
            raise ValueError(f"{member} holds Python objects, which could run code")
        # Elements of zero bytes would let a header promise any number of them.
        if (
            dtype.itemsize == 0
            or handle.tell() + math.prod(shape) * dtype.itemsize != info.file_size
        ):
            raise ValueError(f"{member} does not have the size that its header declares")
    with archive.open(member) as handle, warnings.catch_warnings():
        # A header that Python 2 wrote makes NumPy warn; it reads the array all the same.
        warnings.simplefilter("ignore")
        return npy_format.read_array(handle, allow_pickle=False)


def _check_points(path, name, X, y):
    if X.ndim != 2 or X.shape[1] != 2 or X.dtype.kind != "f" or not np.isfinite(X).all():
        raise WeightsError(
            f"{path}: X_{name} must be a finite float array of shape (N, 2); "
            f"found shape {X.shape}, dtype {X.dtype}"
        )
    if y.shape != (len(X),) or y.dtype.kind not in "iu" or not np.isin(y, (0, 1)).all():
        raise WeightsError(
            f"{path}: y_{name} must hold one label, 0 or 1, for each of the {len(X)} rows "
            f"of X_{name}; found shape {y.shape}, dtype {y.dtype}"
        )
    if len(X) == 0:
        raise WeightsError(f"{path}: the {name} set is empty")


def _too_large(model, coordinate):
    """True if some point with coordinates up to this size could overflow the network.

    The largest value that a layer can put out is at most what it gives when all
    its weights, biases and inputs are positive. The square is taken because the
    evaluation squares the logits.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        largest = np.full((1, 2), coordinate)
        for layer in model.dense_layers:
            largest = largest @ np.abs(layer.weights) + np.abs(layer.biases)
        return not np.isfinite(np.sum(np.square(largest)) * 1e9)


def load_weights(path):
    """Read a weights file written by save_weights.

    Returns (model, split, config): the network with the stored weights, the
    tuple (X_train, y_train, X_test, y_test), and a dict with the keys init,
    noise, n_samples, seed, and epochs. Raises WeightsError, with a message
    that says what to do, when the file is missing, is not a .npz archive of
    numeric arrays, or does not hold what this project writes.
    """
    path = npz_path(path)
    if not path.is_file():
        raise WeightsError(f"no weights file at {path}. {_TRAIN_HINT}")
    arrays = _read_arrays(path)

    version = arrays["format_version"]
    if version.shape != () or version.dtype.kind not in "iu" or int(version) != FORMAT_VERSION:
        raise WeightsError(
            f"{path} does not have the weights format {FORMAT_VERSION}, which this version "
            f"reads. {_TRAIN_HINT}"
        )
    for key, shape in _WEIGHT_SHAPES.items():
        value = arrays[key]
        if value.shape != shape or value.dtype.kind != "f" or not np.isfinite(value).all():
            raise WeightsError(
                f"{path}: {key} must be a finite float array of shape {shape}; "
                f"found shape {value.shape}, dtype {value.dtype}"
            )
    _check_points(path, "train", arrays["X_train"], arrays["y_train"])
    _check_points(path, "test", arrays["X_test"], arrays["y_test"])

    init = arrays["init"]
    try:
        # Letters that no text can hold make NumPy raise a SystemError.
        name = str(init) if init.shape == () and init.dtype.kind == "U" else None
    except (SystemError, ValueError):
        name = None
    if name not in INIT_CHOICES:
        raise WeightsError(f"{path}: init must be one of {', '.join(INIT_CHOICES)}")
    lowest = {"noise": 0.0, "n_samples": 2, "seed": 0, "epochs": 1}
    for key, least in lowest.items():
        value = arrays[key]
        kinds = "f" if key == "noise" else "iu"
        if value.shape != () or value.dtype.kind not in kinds:
            raise WeightsError(f"{path}: {key} must be a single number")
        if not least <= value < np.inf:
            raise WeightsError(f"{path}: {key} is {value}, but must be at least {least:g}")
    config = {
        "init": name,
        "noise": float(arrays["noise"]),
        "n_samples": int(arrays["n_samples"]),
        "seed": int(arrays["seed"]),
        "epochs": int(arrays["epochs"]),
    }

    model = Network(init=config["init"])
    for index, layer in enumerate(model.dense_layers, start=1):
        layer.weights = arrays[f"dense{index}_weights"].astype(np.float64)
        layer.biases = arrays[f"dense{index}_biases"].astype(np.float64)
    split = (arrays["X_train"], arrays["y_train"], arrays["X_test"], arrays["y_test"])
    coordinate = max(MAX_COORDINATE, *(float(np.abs(X).max()) for X in (split[0], split[2])))
    if _too_large(model, coordinate):
        raise WeightsError(f"the weights in {path} are too large to compute with")
    return model, split, config
