"""The test on whole squares of the map: who is tested, and by a network that saw what."""

import numpy as np
import pytest

import new_places
from california_housing_regression.data import COLUMNS
from helpers import fixture_table
from new_places import ask_the_neighbours, deal_singly, deal_squares, predict_without_own_group


def test_deal_singly_gives_equal_groups_and_repeats():
    group = deal_singly(40)
    assert np.bincount(group).tolist() == [8] * 5
    assert np.array_equal(group, deal_singly(40))


def test_deal_squares_keeps_a_square_in_one_group():
    rng = np.random.default_rng(3)
    latitude, longitude = rng.uniform(32, 42, 500), rng.uniform(-124, -114, 500)
    group = deal_squares(latitude, longitude, 1.0)
    squares = {}
    for lat, lon, g in zip(np.floor(latitude), np.floor(longitude), group, strict=True):
        assert squares.setdefault((lat, lon), g) == g
    assert set(group) == set(range(5))


def test_deal_squares_gives_the_next_square_to_the_smallest_group():
    # Squares with 6, 5, 4, 3, 2 and 1 rows: the last one joins the group that has 2.
    latitude = np.repeat(np.arange(6.0), [6, 5, 4, 3, 2, 1]) + 0.5
    group = deal_squares(latitude, np.zeros(21), 1.0)
    assert sorted(np.bincount(group).tolist()) == [3, 3, 4, 5, 6]


def test_a_place_on_a_border_has_one_square():
    # 34.3 / 0.1 is a little below 343 in binary, and must not fall into the square below.
    group = deal_squares(np.array([34.3, 34.35, 34.2, 34.25]), np.full(4, -118.0), 0.1)
    assert group[0] == group[1]
    assert group[2] == group[3]
    assert group[0] != group[2]


def test_shift_moves_the_borders():
    latitude, longitude = np.array([34.2, 34.7, 35.2]), np.full(3, -118.0)
    group = deal_squares(latitude, longitude, 1.0)
    assert group[0] == group[1] != group[2]
    group = deal_squares(latitude, longitude, 1.0, (0.5, 0.0))
    assert group[0] != group[1] == group[2]


def test_ask_the_neighbours_takes_the_mean_of_the_nearest():
    places = np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 2.0], [9.0, 9.0]])
    values = np.array([10.0, 20.0, 60.0, 1000.0])
    asked = np.array([[0.0, 0.1], [0.0, 1.9]])
    assert ask_the_neighbours(places, values, asked, k=2).tolist() == [15.0, 40.0]


def test_no_row_is_predicted_by_a_model_that_saw_it():
    table = fixture_table()
    group = deal_singly(len(table))
    before = predict_without_own_group(table, group, 2, lambda _: None)
    changed = table.copy()
    inside = group == 0
    changed[inside, COLUMNS.index("medianHouseValue")] *= 3
    after = predict_without_own_group(changed, group, 2, lambda _: None)
    for name, prediction in before.items():
        assert np.array_equal(prediction[inside], after[name][inside]), name
        assert not np.array_equal(prediction[~inside], after[name][~inside]), name


def test_main_prints_both_tests(as_housing, monkeypatch, capsys):
    monkeypatch.setattr(new_places, "DEFAULT_EPOCHS", 1)
    assert new_places.main(["--data-dir", str(as_housing), "--side", "0.5"]) == 0
    output = capsys.readouterr().out
    assert "Every block group dealt by itself" in output
    assert "Whole squares, side in degrees: 0.5" in output
    assert output.count("five nearest") == 2
    assert output.count("8 block groups, the network's RMSE is $") == 10


def test_main_names_the_missing_data(tmp_path, capsys):
    assert new_places.main(["--data-dir", str(tmp_path / "none")]) == 1
    assert "Fetch the dataset first" in capsys.readouterr().err


@pytest.mark.parametrize("side", ["0", "3", "nan", "wide"])
def test_main_refuses_an_impossible_side(side):
    with pytest.raises(SystemExit):
        new_places.main(["--side", side])


@pytest.mark.parametrize("shift", ["-0.5", "3", "nan", "north"])
def test_main_refuses_an_impossible_shift(shift):
    with pytest.raises(SystemExit):
        new_places.main(["--shift", "0", shift])
