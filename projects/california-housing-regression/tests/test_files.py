"""Writing a file whole or not at all: early errors, two runs with one target, and odd names."""

import io
import os
import subprocess
import sys

import pytest

from california_housing_regression import files
from california_housing_regression.files import make_printing_safe, replacing, target_problem

windows_only = pytest.mark.skipif(os.name != "nt", reason="a rule of Windows")


def names(directory):
    return sorted(path.name for path in directory.iterdir())


def test_the_target_changes_only_when_the_block_ends_well(tmp_path):
    target = tmp_path / "w.npz"
    target.write_bytes(b"old")
    with replacing(target) as handle:
        handle.write(b"new")
        assert target.read_bytes() == b"old"
    assert target.read_bytes() == b"new"
    assert names(tmp_path) == ["w.npz"]


@pytest.mark.parametrize("error", [OSError("no space left"), KeyboardInterrupt()])
def test_a_failed_block_leaves_the_old_file_and_nothing_else(tmp_path, error):
    target = tmp_path / "w.npz"
    target.write_bytes(b"old")
    with pytest.raises(type(error)), replacing(target) as handle:  # noqa: PT012
        handle.write(b"half")
        raise error
    assert target.read_bytes() == b"old"
    assert names(tmp_path) == ["w.npz"]


def test_a_place_that_cannot_be_written_is_reported_before_the_work(tmp_path):
    worked = []
    with pytest.raises(OSError), replacing(tmp_path / "absent" / "w.npz"):  # noqa: PT011
        worked.append(1)
    assert worked == []


def test_a_busy_target_is_tried_again(tmp_path, monkeypatch):
    target, real, calls = tmp_path / "w.npz", os.replace, []

    def busy_twice(source, destination):
        calls.append(source)
        if len(calls) < 3:
            raise PermissionError("in use")
        real(source, destination)

    monkeypatch.setattr(files, "PAUSE_SECONDS", 0)
    monkeypatch.setattr(os, "replace", busy_twice)
    with replacing(target) as handle:
        handle.write(b"new")
    assert target.read_bytes() == b"new"
    assert len(calls) == 3


def test_a_target_that_stays_busy_is_an_error_that_names_the_finished_file(tmp_path, monkeypatch):
    def busy(source, destination):
        raise PermissionError("in use")

    monkeypatch.setattr(files, "REPLACE_SECONDS", 0.01)
    monkeypatch.setattr(files, "PAUSE_SECONDS", 0.001)
    monkeypatch.setattr(os, "replace", busy)
    with (
        pytest.raises(OSError, match=r"in use. The finished file is .*part; rename"),
        replacing(tmp_path / "w.npz") as handle,
    ):
        handle.write(b"new")
    (kept,) = tmp_path.iterdir()
    assert kept.name == f"w.npz.{os.getpid()}.part"
    assert kept.read_bytes() == b"new"


def test_ctrl_c_during_the_wait_names_the_finished_file(tmp_path, monkeypatch):
    def busy(source, destination):
        raise PermissionError("in use")

    def ctrl_c(seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", busy)
    monkeypatch.setattr(files.time, "sleep", ctrl_c)
    with pytest.raises(KeyboardInterrupt) as stop, replacing(tmp_path / "w.npz") as handle:
        handle.write(b"new")
    (kept,) = tmp_path.iterdir()
    assert kept.read_bytes() == b"new"
    assert stop.value.__notes__ == [f"The finished file is {kept}; rename it to use it"]


def test_ctrl_c_after_the_renaming_names_nothing(tmp_path, monkeypatch):
    real = os.replace

    def replace_and_stop(source, destination):
        real(source, destination)
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", replace_and_stop)
    with pytest.raises(KeyboardInterrupt) as stop, replacing(tmp_path / "w.npz") as handle:
        handle.write(b"new")
    assert not hasattr(stop.value, "__notes__")
    assert names(tmp_path) == ["w.npz"]


WRITER = """
import sys
from california_housing_regression.files import replacing
for _ in range(60):
    with replacing("both.npz") as handle:
        handle.write(sys.argv[1].encode() * 50_000)
"""


def test_two_processes_can_write_to_one_name(tmp_path):
    both = [
        subprocess.Popen(
            [sys.executable, "-c", WRITER, letter], cwd=tmp_path, stderr=subprocess.PIPE, text=True
        )
        for letter in "ab"
    ]
    errors = [process.communicate(timeout=90)[1] for process in both]
    assert [process.returncode for process in both] == [0, 0], errors
    assert names(tmp_path) == ["both.npz"]
    assert (tmp_path / "both.npz").read_bytes() in (b"a" * 50_000, b"b" * 50_000)


@windows_only
@pytest.mark.parametrize("name", ["con.npz", "nul.npz", "a?b.npz", "ab:c.npz"])
def test_names_that_windows_reserves_are_refused(tmp_path, name):
    assert "Windows does not allow" in target_problem(tmp_path / name)


def test_a_directory_and_a_protected_file_are_refused(tmp_path):
    assert target_problem(tmp_path / "new.npz") is None
    assert "is a directory" in target_problem(tmp_path)
    kept = tmp_path / "kept.npz"
    kept.write_bytes(b"")
    assert target_problem(kept) is None
    kept.chmod(0o444)
    if not os.access(kept, os.W_OK):
        assert "is write-protected" in target_problem(kept)
    kept.chmod(0o666)


def test_a_name_that_the_output_cannot_hold_is_printed_with_escapes(monkeypatch):
    buffer = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(buffer, encoding="cp1252"))
    make_printing_safe()
    print("wrote \u043c\u043e.npz")
    sys.stdout.flush()
    assert buffer.getvalue().split() == [b"wrote", b"\\u043c\\u043e.npz"]


def test_an_output_without_an_encoding_is_left_alone(monkeypatch):
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    make_printing_safe()
