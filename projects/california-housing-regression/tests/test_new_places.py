"""The test on whole squares of the map: who is tested, and by a network that saw what."""

import numpy as np
import pytest

import new_places
from california_housing_regression.data import COLUMNS
from helpers import fixture_table
from new_places import (
    INCOME_WEIGHTS,
    ask_the_neighbours,
    choose_income_weight,
    deal_singly,
    deal_squares,
    line_with_products,
    more_columns,
    predict_without_own_group,
)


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


@pytest.mark.parametrize(("by_income", "expected"), [(True, max), (False, min)])
def test_the_income_weight_follows_what_the_training_rows_show(by_income, expected):
    rng = np.random.default_rng(1)
    places, income = rng.uniform(0, 1, (2000, 2)), rng.normal(size=2000)
    values = income if by_income else places[:, 0]
    weight = choose_income_weight(places, income, values, deal_singly(2000))
    assert weight == expected(INCOME_WEIGHTS)


def test_the_income_weight_is_chosen_without_the_tested_rows(monkeypatch):
    table = fixture_table()
    group = deal_singly(len(table))
    seen = []

    def record(places, income, values, groups):
        seen.append((len(values), set(groups.tolist())))
        return 0.1

    monkeypatch.setattr(new_places, "choose_income_weight", record)
    predict_without_own_group(table, group, 1, lambda _: None)
    assert seen == [(32, set(range(5)) - {number}) for number in range(5)]


def inputs(rows=400):
    rng = np.random.default_rng(2)
    X = np.column_stack([rng.normal(size=(rows, 8))])
    X[:, 2:6] = np.exp(X[:, 2:6])
    return X


def test_the_longer_line_has_logarithms_squares_and_products():
    X, train = inputs(), np.arange(400) < 300
    columns = more_columns(X, train)
    assert columns.shape == (400, 44)
    plain = X.copy()
    plain[:, 2:6] = np.log(plain[:, 2:6])
    plain = (plain - plain[:300].mean(axis=0)) / plain[:300].std(axis=0)
    assert np.allclose(columns[:, :8], plain)
    assert np.allclose(columns[:, 8], plain[:, 0] ** 2)
    assert np.allclose(columns[:, 9], plain[:, 0] * plain[:, 1])
    assert np.allclose(columns[:, -1], plain[:, 7] ** 2)


def test_the_longer_line_finds_a_product_and_a_logarithm():
    X, train = inputs(), np.arange(400) < 300
    value = 5.0 + 2.0 * X[:, 0] * X[:, 7] - 3.0 * np.log(X[:, 4]) + X[:, 1] ** 2
    assert np.allclose(line_with_products(X, value, train), value)


def test_the_longer_line_learns_nothing_from_the_tested_rows():
    X, train = inputs(), np.arange(400) < 300
    value = X[:, 0]
    before = line_with_products(X, value, train)
    X[399], value[399] = 50.0, 1e9
    after = line_with_products(X, value, train)
    assert np.array_equal(before[:399], after[:399])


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
    assert output.count("line with products") == 2
    assert output.count("ten, place + income") == 2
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
