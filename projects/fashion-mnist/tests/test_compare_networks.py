"""The script that compares several trained networks."""

import numpy as np
import pytest

import compare_networks
from fashion_mnist.model import Network


def test_the_group_furthest_from_the_truth_can_be_too_sure_or_too_careful():
    sure = np.array([0.55, 0.55, 0.95, 0.95])
    careful = compare_networks.worst_band(sure, np.array([True, True, True, True]))
    assert careful == pytest.approx((0.5, 2, -0.45))
    too_sure = compare_networks.worst_band(sure, np.array([True, False, False, False]))
    assert too_sure == pytest.approx((0.9, 2, 0.95))


def test_shared_mistakes_come_with_the_most_certain_first():
    y = np.array([0, 1, 2, 3, 4])
    predicted = np.array([[0, 2, 1, 3, 9], [0, 2, 1, 0, 9]])
    sure = np.array([[0.9, 0.9, 0.99, 0.9, 0.7], [0.9, 0.4, 0.98, 0.9, 0.8]])
    agreed, wrong = compare_networks.shared(predicted, sure, y)
    assert agreed == 4
    assert wrong.tolist() == [2, 4, 1]


def test_the_script_prints_one_row_per_network(tmp_path, as_fashion_mnist, capsys):
    paths = [str(tmp_path / f"{k}.npz") for k in range(2)]
    for path in paths:
        Network().save(path)
    assert compare_networks.main([*paths, "--data-dir", str(as_fashion_mnist)]) == 0
    out = capsys.readouterr().out
    assert [line.split()[0] for line in out.splitlines()[1:3]] == ["0", "1"]
    assert "all 2 give one answer to " in out
    assert out.isascii()


def test_the_script_says_what_is_missing(tmp_path, as_fashion_mnist, capsys):
    missing = str(tmp_path / "none.npz")
    assert compare_networks.main([missing, "--data-dir", str(as_fashion_mnist)]) == 1
    assert "does not exist" in capsys.readouterr().err
