"""The price bands, on numbers that can be checked by hand."""

import numpy as np
import pytest

import how_wrong
from california_housing_regression.train import train
from how_wrong import bands, format_bands, share_within

PUBLISHED = np.array([80_000.0, 100_000.0, 240_000.0, 500_001.0])
PREDICTED = np.array([90_000.0, 130_000.0, 180_000.0, 420_001.0])


def test_bands_by_published_value():
    rows = bands(PUBLISHED, PUBLISHED, PREDICTED)
    assert [(low, high) for low, high, _ in rows] == [
        (-np.inf, 100_000),
        (100_000, 150_000),
        (200_000, 250_000),
        (400_000, np.inf),
    ]
    assert [round(r.mean_error) for *_, r in rows] == [10_000, 30_000, -60_000, -80_000]


def test_bands_by_predicted_value_hold_every_row_once():
    predicted = np.array([-5_000.0, 130_000.0, 180_000.0, 900_000.0])
    rows = bands(predicted, PUBLISHED, predicted)
    assert sum(r.n for *_, r in rows) == 4
    assert rows[0][:2] == (-np.inf, 100_000)
    assert rows[-1][:2] == (400_000, np.inf)


def test_share_within_counts_the_limit_itself():
    assert share_within(PUBLISHED, PREDICTED, 10_000) == 0.25
    assert share_within(PUBLISHED, PREDICTED, 60_000) == 0.75
    assert share_within(PUBLISHED, PREDICTED, 80_000) == 1.0


def test_format_bands_names_the_open_ends_and_shows_the_sign():
    lines = format_bands("by published value", bands(PUBLISHED, PUBLISHED, PREDICTED)).splitlines()
    assert lines[1].split() == ["under", "$100,000", "1", "+10,000", "10,000"]
    assert lines[2].split() == ["$100,000", "to", "$150,000", "1", "+30,000", "30,000"]
    assert lines[-1].split() == ["$400,000", "or", "more", "1", "-80,000", "80,000"]


@pytest.fixture
def weights(as_housing, tmp_path):
    path = tmp_path / "weights.npz"
    train(as_housing, path, epochs=2, batch_size=8, log=lambda _: None)
    return path


def test_main_prints_the_tables(as_housing, weights, capsys):
    assert how_wrong.main(["--data-dir", str(as_housing), "--weights", str(weights)]) == 0
    output = capsys.readouterr().out
    assert "of 8" in output
    assert "by published value" in output
    assert "by predicted value" in output
    assert "recorded at the cap of $500,001: 0;" in output


def test_main_refuses_weights_of_another_split(as_housing, weights, capsys):
    arguments = ["--data-dir", str(as_housing), "--weights", str(weights), "--seed", "1"]
    assert how_wrong.main(arguments) == 1
    assert "was trained with another seed" in capsys.readouterr().err


def test_main_refuses_weights_that_overflow(as_housing, weights, capsys):
    with np.load(weights) as archive:
        arrays = dict(archive)
    arrays["dense1_weights"] = np.full_like(arrays["dense1_weights"], 1e300)
    arrays["dense2_weights"] = np.full_like(arrays["dense2_weights"], 1e300)
    np.savez(weights, **arrays)
    with np.errstate(all="ignore"):
        assert how_wrong.main(["--data-dir", str(as_housing), "--weights", str(weights)]) == 1
    assert "too large to compute with" in capsys.readouterr().err


def test_main_names_the_missing_file(as_housing, tmp_path, capsys):
    missing = tmp_path / "none.npz"
    assert how_wrong.main(["--data-dir", str(as_housing), "--weights", str(missing)]) == 1
    assert "does not exist. Train first" in capsys.readouterr().err


@pytest.mark.parametrize("seed", ["-1", "4294967296", "x"])
def test_main_refuses_an_impossible_seed(seed):
    with pytest.raises(SystemExit):
        how_wrong.main(["--seed", seed])
