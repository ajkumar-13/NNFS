"""The script that compares how sure the network is with how often it is right."""

import numpy as np
import pytest

import how_sure
from fashion_mnist.model import Network


def test_every_picture_falls_into_exactly_one_band():
    sure = np.array([0.2, 0.5, 0.5999, 0.6, 0.95, 0.99, 1.0])
    right = np.array([False, True, False, True, True, True, False])
    rows = how_sure.bands(sure, right)
    assert [(low, count) for low, count, _, _ in rows] == [
        (0.0, 1),
        (0.5, 2),
        (0.6, 1),
        (0.9, 1),
        (0.99, 2),
    ]
    assert [share for *_, share in rows] == [0.0, 0.5, 1.0, 1.0, 0.5]


def test_an_answer_exactly_at_the_limit_is_kept():
    sure = np.array([0.89, 0.9, 0.95])
    right = np.array([False, False, True])
    assert how_sure.handed_over(sure, right, 0.9) == (2, 1)
    assert how_sure.handed_over(sure, right, 0.99) == (0, 0)


def test_answers_are_the_largest_probability_and_its_class():
    network = Network(n_inputs=4, n_hidden=3, n_classes=3)
    X = np.random.RandomState(1).random_sample((5, 4))
    predicted, sure = how_sure.answers(network, X)
    network.forward(X, np.zeros(5, dtype=np.int64), training=False)
    output = network.loss_activation.output
    assert np.array_equal(predicted, network.predictions())
    assert np.array_equal(sure, output[np.arange(5), predicted])


def test_the_script_prints_three_tables(tmp_path, as_fashion_mnist, capsys):
    weights = tmp_path / "w.npz"
    Network().save(weights)
    assert how_sure.main(["--data-dir", str(as_fashion_mnist), "--weights", str(weights)]) == 0
    out = capsys.readouterr().out
    first, second, third = out.split("\n\n")
    assert first.startswith("sure of the answer")
    assert [line.split()[0] for line in second.splitlines()[1:]] == [
        f"{limit:.2f}" for limit in how_sure.LIMITS
    ]
    assert [line[:24].strip() for line in third.splitlines()[1:]] == [
        "upside down",
        "light and dark swapped",
        "noise",
    ]
    assert out.isascii()


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_the_script_refuses_weights_that_overflow(tmp_path, as_fashion_mnist, capsys):
    network = Network()
    for layer in network.dense_layers:
        layer.weights = np.full_like(layer.weights, 1e200)
    weights = tmp_path / "w.npz"
    network.save(weights)
    assert how_sure.main(["--data-dir", str(as_fashion_mnist), "--weights", str(weights)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "too large to compute with" in captured.err


def test_the_script_says_what_is_missing(tmp_path, as_fashion_mnist, capsys):
    missing = str(tmp_path / "none.npz")
    assert how_sure.main(["--data-dir", str(as_fashion_mnist), "--weights", missing]) == 1
    assert "does not exist" in capsys.readouterr().err
