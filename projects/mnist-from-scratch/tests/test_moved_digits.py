"""The script that moves the test digits: the move itself, and one run on the tiny dataset."""

import re

import numpy as np
import pytest

import moved_digits
from mnist_from_scratch.model import Network


@pytest.mark.parametrize(
    ("down", "right", "place"),
    [(0, 0, (10, 12)), (0, 3, (10, 15)), (0, -3, (10, 9)), (2, 0, (12, 12)), (-2, 0, (8, 12))],
)
def test_a_digit_moves_as_a_whole(down, right, place):
    images = np.zeros((1, 28, 28))
    images[0, 10, 12] = 1.0
    moved = moved_digits.move(images, down, right)
    assert moved.sum() == 1.0
    assert moved[(0, *place)] == 1.0


def test_what_leaves_the_picture_does_not_come_back_on_the_other_side():
    images = np.zeros((1, 28, 28))
    images[0, 5, 27] = 1.0
    assert moved_digits.move(images, 0, 1).sum() == 0.0


def test_the_script_prints_one_row_per_distance(tmp_path, as_mnist, capsys):
    weights = tmp_path / "w.npz"
    Network().save(weights)
    assert moved_digits.main(["--data-dir", str(as_mnist), "--weights", str(weights)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "correct out of 6 test digits"
    assert [int(line.split()[0]) for line in lines[2:9]] == list(range(7))
    assert re.fullmatch(
        r"dark ink on light paper: \d correct, \d+ percent sure on average, "
        r"100\.0 percent of the answers below 0\.9",
        lines[9],
    )


def test_the_script_refuses_weights_that_overflow(tmp_path, as_mnist, capsys):
    network = Network()
    network.dense1.weights = np.full_like(network.dense1.weights, 1e308)
    weights = tmp_path / "w.npz"
    network.save(weights)
    assert moved_digits.main(["--data-dir", str(as_mnist), "--weights", str(weights)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "error: the weights are too large to compute with\n"


def test_the_script_says_what_is_missing(tmp_path, as_mnist, capsys):
    missing = str(tmp_path / "none.npz")
    assert moved_digits.main(["--data-dir", str(as_mnist), "--weights", missing]) == 1
    assert "does not exist" in capsys.readouterr().err
