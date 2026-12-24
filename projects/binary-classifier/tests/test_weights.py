"""Weights files: the round trip, and every way a file can fail to be one."""

import io
import os
import pickle
import zipfile

import numpy as np
import pytest
from numpy.lib import format as npy_format

from binary_classifier.model import (
    Network,
    WeightsError,
    load_weights,
    npz_path,
    output_path,
    save_weights,
)

CONFIG = {"noise": 0.1, "n_samples": 10, "seed": 3, "epochs": 5}


def make_split():
    X_train = np.array([[0.0, 1.0], [1.0, -0.5], [0.5, 0.5], [-1.0, 0.0]], dtype=np.float32)
    y_train = np.array([0, 1, 0, 0], dtype=np.int64)
    X_test = np.array([[2.0, 0.5], [0.0, 0.9]], dtype=np.float32)
    y_test = np.array([1, 0], dtype=np.int64)
    return X_train, y_train, X_test, y_test


@pytest.fixture
def saved(tmp_path):
    """A valid weights file under tmp_path: (path, model)."""
    np.random.seed(0)
    model = Network(init="xavier")
    path = save_weights(tmp_path / "model.npz", model, make_split(), CONFIG)
    return path, model


def rewrite(path, **changes):
    """Rewrite the archive at path with some arrays replaced, or removed when the value is None."""
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    for key, value in changes.items():
        if value is None:
            del arrays[key]
        else:
            arrays[key] = value
    np.savez(path, **arrays)


# --- the round trip ------------------------------------------------------------------------


def test_round_trip_restores_weights_split_and_configuration(saved):
    path, model = saved
    loaded, split, config = load_weights(path)
    for original, restored in zip(model.dense_layers, loaded.dense_layers, strict=True):
        np.testing.assert_array_equal(restored.weights, original.weights)
        np.testing.assert_array_equal(restored.biases, original.biases)
    for original, restored in zip(make_split(), split, strict=True):
        np.testing.assert_array_equal(restored, original)
        assert restored.dtype == original.dtype
    assert config == {"init": "xavier", **CONFIG}
    assert loaded.init == "xavier"

    X = np.array([[0.2, 0.1], [1.5, -0.3]], dtype=np.float32)
    np.testing.assert_array_equal(loaded.predict_proba(X), model.predict_proba(X))


def test_weights_holds_no_pickled_objects(saved):
    path, _ = saved
    with np.load(path, allow_pickle=False) as archive:
        kinds = {key: archive[key].dtype.kind for key in archive.files}
    assert set(kinds.values()) <= {"f", "i", "U"}
    assert len(kinds) == 16


def test_loading_accepts_a_string_path(saved):
    path, _ = saved
    _, _, config = load_weights(str(path))
    assert config["seed"] == 3


# --- names and locations -------------------------------------------------------------------


def test_missing_file_says_how_to_train_one(tmp_path):
    with pytest.raises(
        WeightsError,
        match=r"no weights file at .*absent.npz.* Train one with: "
        "uv run --no-dev python -m binary_classifier.train",
    ):
        load_weights(tmp_path / "absent.npz")


def test_pickle_names_are_refused_for_reading_and_writing(tmp_path):
    old = tmp_path / "moons_weights.pkl"
    old.write_bytes(pickle.dumps({"dense1": None}))
    with pytest.raises(WeightsError, match=r"pickle file.*no longer read or written.*.npz"):
        load_weights(old)
    with pytest.raises(WeightsError, match=r"pickle file"):
        save_weights(old, Network(), make_split(), CONFIG)


def test_other_suffixes_are_refused():
    with pytest.raises(WeightsError, match=r"the weights name must end in .npz, got w.bin"):
        npz_path("w.bin")
    with pytest.raises(WeightsError, match=r"the decision grid name must end in .npz"):
        npz_path("grid", what="decision grid")


def test_writing_into_a_missing_directory_is_refused(tmp_path):
    target = tmp_path / "no_such_dir" / "model.npz"
    with pytest.raises(WeightsError, match=r"does not exist; create it or choose another"):
        output_path(target)
    with pytest.raises(WeightsError, match=r"does not exist"):
        save_weights(target, Network(), make_split(), CONFIG)
    assert not target.parent.exists()


def test_a_write_failure_is_reported(tmp_path):
    blocked = tmp_path / "taken.npz"
    blocked.mkdir()
    with pytest.raises(WeightsError, match=r"could not write the weights file"):
        save_weights(blocked, Network(), make_split(), CONFIG)


# --- files that are not weights files --------------------------------------------------------


class WouldRunOnUnpickle:
    """Unpickling an instance would create a directory: proof that code ran."""

    def __init__(self, target):
        self.target = target

    def __reduce__(self):
        return (os.mkdir, (self.target,))


def test_a_pickle_renamed_to_npz_is_refused_and_never_executed(tmp_path):
    marker = tmp_path / "code_ran"
    disguised = tmp_path / "disguised.npz"
    disguised.write_bytes(pickle.dumps(WouldRunOnUnpickle(str(marker))))
    with pytest.raises(WeightsError, match=r"cannot be read as a .npz weights file"):
        load_weights(disguised)
    assert not marker.exists()


def test_an_object_array_inside_the_archive_is_refused_and_never_executed(saved, tmp_path):
    path, _ = saved
    marker = tmp_path / "code_ran"
    payload = np.empty((), dtype=object)
    payload[()] = WouldRunOnUnpickle(str(marker))
    rewrite(path, init=payload)
    with pytest.raises(WeightsError, match=r"cannot be read as a .npz weights file"):
        load_weights(path)
    assert not marker.exists()


def test_garbage_and_truncated_files_are_refused(saved, tmp_path):
    garbage = tmp_path / "garbage.npz"
    garbage.write_bytes(b"this is not a zip archive")
    with pytest.raises(WeightsError, match=r"cannot be read as a .npz weights file"):
        load_weights(garbage)

    empty = tmp_path / "empty.npz"
    empty.write_bytes(b"")
    with pytest.raises(WeightsError, match=r"cannot be read as a .npz weights file"):
        load_weights(empty)

    path, _ = saved
    truncated = tmp_path / "truncated.npz"
    truncated.write_bytes(path.read_bytes()[:400])
    with pytest.raises(WeightsError, match=r"cannot be read as a .npz weights file"):
        load_weights(truncated)


def test_a_single_array_file_is_refused(tmp_path):
    single = tmp_path / "single.npz"
    with single.open("wb") as handle:
        np.save(handle, np.zeros((2, 16)))
    with pytest.raises(WeightsError, match=r"cannot be read as a .npz weights file"):
        load_weights(single)


def test_a_missing_array_is_named(saved):
    path, _ = saved
    rewrite(path, dense2_biases=None, seed=None)
    with pytest.raises(WeightsError, match=r"it lacks dense2_biases, seed"):
        load_weights(path)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        (
            {"dense1_weights": np.zeros((2, 8))},
            "dense1_weights must be a finite float array of "
            r"shape \(2, 16\); found shape \(2, 8\)",
        ),
        ({"dense3_biases": np.array([[np.nan]])}, "dense3_biases must be a finite float array"),
        (
            {"dense2_weights": np.zeros((16, 16), dtype=np.int64)},
            "dense2_weights must be a finite float array",
        ),
        (
            {"X_test": np.zeros((2, 3), dtype=np.float32)},
            "X_test must be a finite float array of "
            r"shape \(N, 2\)",
        ),
        ({"X_train": np.full((4, 2), np.inf, dtype=np.float32)}, "X_train must be a finite float"),
        ({"y_test": np.array([1, 2])}, "y_test must hold one label, 0 or 1"),
        (
            {"y_train": np.array([0, 1, 0])},
            "y_train must hold one label, 0 or 1, for each of the 4",
        ),
        ({"y_test": np.array([0.0, 1.0])}, "y_test must hold one label"),
        (
            {"X_test": np.zeros((0, 2), dtype=np.float32), "y_test": np.zeros(0, dtype=np.int64)},
            "the test set is empty",
        ),
        ({"format_version": np.array(2)}, "does not have the weights format 1"),
        ({"format_version": np.array([1, 1])}, "does not have the weights format 1"),
        ({"init": np.array("lecun")}, "init must be one of he, xavier, small"),
        ({"init": np.array(3)}, "init must be one of"),
        ({"noise": np.array([0.1, 0.2])}, "noise must be a single number"),
        ({"epochs": np.array(2.5)}, "epochs must be a single number"),
        ({"epochs": np.array(0)}, "epochs is 0, but must be at least 1"),
        ({"seed": np.array(-4)}, "seed is -4, but must be at least 0"),
        ({"noise": np.array(np.nan)}, "noise is nan"),
        ({"noise": np.array(np.inf)}, "noise is inf"),
    ],
)
def test_wrong_contents_are_refused_with_the_reason(saved, changes, message):
    path, _ = saved
    rewrite(path, **changes)
    with pytest.raises(WeightsError, match=message):
        load_weights(path)


# --- crafted files --------------------------------------------------------------------------------


def members(path):
    """The raw bytes of every member of an archive, by name."""
    with zipfile.ZipFile(path) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def write_members(path, contents, compression=zipfile.ZIP_STORED):
    with zipfile.ZipFile(path, "w", compression) as archive:
        for name, data in contents.items():
            archive.writestr(name, data)


def npy_with_header(header, data=b""):
    """A .npy member whose header is the given text."""
    text = header.encode("latin1") + b"\n"
    return b"\x93NUMPY\x01\x00" + len(text).to_bytes(2, "little") + text + data


def test_an_extra_array_is_refused(saved):
    path, _ = saved
    rewrite(path, passenger=np.zeros(3))
    with pytest.raises(WeightsError, match="it holds 17 arrays, not 16"):
        load_weights(path)


def test_a_compressed_archive_is_refused(saved):
    path, _ = saved
    write_members(path, members(path), zipfile.ZIP_DEFLATED)
    with pytest.raises(WeightsError, match="is compressed"):
        load_weights(path)


def test_an_encrypted_member_is_refused(saved):
    path, _ = saved
    data = bytearray(path.read_bytes())
    entry = data.rindex(b"PK\x01\x02")
    data[entry + 8] |= 1
    path.write_bytes(data)
    with pytest.raises(WeightsError, match="is encrypted"):
        load_weights(path)


@pytest.mark.filterwarnings("error")
def test_two_arrays_in_one_place_are_refused_without_a_warning(saved):
    path, _ = saved
    data = bytearray(path.read_bytes())
    second = data.index(b"PK\x01\x02", data.index(b"PK\x01\x02") + 1)
    data[second + 42 : second + 46] = bytes(4)  # the place of the second array: that of the first
    path.write_bytes(data)
    with pytest.raises(WeightsError, match="differ"):
        load_weights(path)


def test_two_different_sizes_are_refused(saved):
    path, _ = saved
    data = bytearray(path.read_bytes())
    entry = data.rindex(b"PK\x01\x02")
    data[entry + 24 : entry + 28] = (2**31).to_bytes(4, "little")
    path.write_bytes(data)
    with pytest.raises(WeightsError, match="has two different sizes"):
        load_weights(path)


@pytest.mark.parametrize(
    "header",
    [
        # 10 ** 12 rows, of which the file holds none.
        "{'descr': '<f4', 'fortran_order': False, 'shape': (1000000000000, 2), }",
        "{'descr': '<f4', 'fortran_order': False, 'shape': (-1, 2), }",
        "{'descr': '<f4', 'fortran_order': False, 'shape': (True, 2), }",
        "{'descr': '|O', 'fortran_order': False, 'shape': (1, 2), }",
        "{'descr': '<f4', 'fortran_order': False, 'shape': (1, 2)",
        "(" * 5_000,
        "not a header",
    ],
)
def test_a_crafted_header_is_refused_before_any_data_is_read(saved, monkeypatch, header):
    path, _ = saved
    contents = members(path)
    contents["X_train.npy"] = npy_with_header(header, bytes(8))

    def read_array(handle, **kwargs):
        pytest.fail("the data must not be read") if "X_train" in handle.name else None
        return original(handle, **kwargs)

    original = npy_format.read_array
    monkeypatch.setattr(npy_format, "read_array", read_array)
    write_members(path, contents)
    with pytest.raises(WeightsError, match=r"cannot be read as a .npz weights file"):
        load_weights(path)


def crafted_headers():
    """A few hundred headers: every part of a good one replaced by everything that comes to mind."""
    descr = [
        "()",
        "('<f8',)",
        "('<f8', ())",
        "('<f8', (0,))",
        "('<f8', (3,))",
        "('<f8', 9999999999)",
    ]
    descr += ["[]", "[()]", "[5]", "[('a',)]", "[('a', '|O')]", "[('a', ())]", "[('', '<f8')]"]
    descr += ["{}", "{'names': []}", "{'names': ['a'], 'formats': []}", "{'a': ('<f8',)}"]
    descr += [
        "5",
        "None",
        "True",
        "''",
        "' '",
        "','",
        "'f8,f8'",
        "'(2'",
        "'<f'",
        "'<M8[x]'",
        "'|V0'",
    ]
    descr += ["b'<f8'", "'\\ud800'", "'<f0'", "'S99999999999999999999'", "1e999", "...", "'<f8'"]
    shape = ["(2, 16)", "()", "[]", "5", "None", "((1,),)", "(-1, 5)", "(True,)", "(1e3,)", "'ab'"]
    order = ["False", "None"]
    good = "{'descr': %s, 'fortran_order': %s, 'shape': %s, }"
    texts = [good % (d, o, s) for d in descr for s in shape for o in order]
    texts += [
        "",
        "{",
        "{}",
        "[]",
        "()",
        "{'descr'}",
        "{1: 2}",
        "{**{}}",
        "\\",
        "'",
        "\x00",
        "0x",
        "é",
    ]
    return texts


def test_every_crafted_header_is_refused_with_a_sentence(saved):
    path, _ = saved
    contents = members(path)
    for text in crafted_headers():
        contents["dense1_weights.npy"] = npy_with_header(text)
        write_members(path, contents)
        with pytest.raises(WeightsError):
            load_weights(path)


# Python 2 wrote long numbers with an L, and NumPy warns about them with a path of its source.
@pytest.mark.filterwarnings("error")
def test_a_header_from_python_2_is_read_without_a_warning(saved):
    path, _ = saved
    contents = members(path)
    text = "{'descr': '<f8', 'fortran_order': False, 'shape': (2L, 16L), }"
    data = np.full(32, 0.5).tobytes()
    contents["dense1_weights.npy"] = npy_with_header(text.ljust(117), data)
    write_members(path, contents)
    model, _, _ = load_weights(path)
    assert np.all(model.dense1.weights == 0.5)


# ReLU turns minus infinity into 0, so a large negative weight leaves the logits finite.
@pytest.mark.parametrize("columns", [slice(None), 0], ids=["layer", "column"])
@pytest.mark.parametrize("key", ["dense1_weights", "dense2_weights", "dense3_weights"])
@pytest.mark.parametrize("size", [1e308, 1e200, 1e160, -1e308])
def test_weights_too_large_to_compute_with_are_refused(saved, size, key, columns):
    path, model = saved
    weights = model.weights()[key].copy()
    weights[:, columns] = size
    rewrite(path, **{key: weights})
    with pytest.raises(WeightsError, match="are too large to compute with"):
        load_weights(path)


@pytest.mark.parametrize("name", ["format_version", "init", "noise"])
@pytest.mark.parametrize("descr", ["<U0", "|S0", "|V0"])
def test_elements_without_bytes_are_refused(saved, name, descr):
    # 2 ** 62 of them fit into a file of any size, and a list of them into no memory.
    path, _ = saved
    contents = members(path)
    contents[f"{name}.npy"] = npy_with_header(
        f"{{'descr': '{descr}', 'fortran_order': False, 'shape': ({2**62},), }}"
    )
    write_members(path, contents)
    with pytest.raises(WeightsError, match="cannot be read as a"):
        load_weights(path)


def test_letters_that_do_not_exist_are_refused(saved):
    path, _ = saved
    contents = members(path)
    contents["init.npy"] = npy_with_header(
        "{'descr': '<U1', 'fortran_order': False, 'shape': (), }", b"\xff" * 4
    )
    write_members(path, contents)
    with pytest.raises(WeightsError, match="init must be one of"):
        load_weights(path)


def test_weights_that_are_not_finite_are_not_written(tmp_path):
    model = Network()
    model.dense2.weights[3, 3] = np.nan
    with pytest.raises(WeightsError, match="did not end in finite weights"):
        save_weights(tmp_path / "w.npz", model, make_split(), CONFIG)
    assert list(tmp_path.iterdir()) == []


def test_another_format_version_of_an_array_is_refused(saved):
    path, _ = saved
    contents = members(path)
    buffer = io.BytesIO()
    npy_format.write_array(buffer, np.zeros((1, 1)), version=(2, 0))
    contents["dense3_biases.npy"] = buffer.getvalue()
    write_members(path, contents)
    with pytest.raises(WeightsError, match="unsupported"):
        load_weights(path)


def test_bytes_in_front_of_the_archive_do_not_change_what_is_read(saved, tmp_path):
    # numpy.load would look at the first bytes and read the array placed there.
    path, model = saved
    buffer = io.BytesIO()
    np.save(buffer, np.ones(3))
    longer = tmp_path / "longer.npz"
    longer.write_bytes(buffer.getvalue() + path.read_bytes())
    loaded, _, _ = load_weights(longer)
    assert loaded.fingerprint() == model.fingerprint()


def test_a_failed_write_keeps_the_old_file(saved, monkeypatch):
    path, model = saved
    before = path.read_bytes()

    def full_disk(handle, **arrays):
        handle.write(b"half")
        raise OSError("no space left")

    monkeypatch.setattr(np, "savez", full_disk)
    with pytest.raises(WeightsError, match="no space left"):
        save_weights(path, model, make_split(), CONFIG)
    assert path.read_bytes() == before
    assert [p.name for p in path.parent.iterdir()] == [path.name]


# --- fingerprints ---------------------------------------------------------------------------------


def test_fingerprints_see_a_change_and_the_rounded_one_ignores_the_last_digits(saved):
    path, model = saved
    exact, rounded = model.fingerprint(), model.rounded_fingerprint()
    loaded, _, _ = load_weights(path)
    assert (loaded.fingerprint(), loaded.rounded_fingerprint()) == (exact, rounded)

    # Biases start at zero, so this is far from a rounding border.
    loaded.dense1.biases[0, 0] = -1e-12
    assert loaded.fingerprint() != exact
    assert loaded.rounded_fingerprint() == rounded
    loaded.dense1.biases[0, 0] = 1e-6
    assert loaded.rounded_fingerprint() != rounded
