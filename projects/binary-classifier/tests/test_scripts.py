"""The scripts: the line, the best possible rule, the comparison, and the picture."""

import xml.etree.ElementTree as ElementTree

import numpy as np
import pytest

import draw_boundary
import how_good
import seed_sweep
from binary_classifier.data import make_moons
from binary_classifier.model import save_weights

# --- the straight line -----------------------------------------------------------------------


def test_the_line_finds_the_minimum_of_the_loss():
    X, y = make_moons(200, 0.2, seed=1)
    weights = how_good.fit_line(X, y)
    design = np.column_stack([X, np.ones(len(X))])

    def loss(w):
        logits = design @ w
        return float(np.mean(np.logaddexp(0.0, logits) - y * logits))

    rng = np.random.default_rng(0)
    for _ in range(50):
        assert loss(weights) < loss(weights + 0.05 * rng.normal(size=3))


def test_the_line_recovers_a_known_one():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(200_000, 2))
    chance = 1.0 / (1.0 + np.exp(-(1.5 * X[:, 0] - 0.7 * X[:, 1] + 0.3)))
    y = (rng.random(len(X)) < chance).astype(np.int64)
    np.testing.assert_allclose(how_good.fit_line(X, y), [1.5, -0.7, 0.3], atol=0.03)


def test_the_line_stays_finite_when_the_classes_can_be_separated():
    X = np.array([[-2.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    y = np.array([0, 0, 1, 1])
    weights = how_good.fit_line(X, y)
    assert np.isfinite(weights).all()
    np.testing.assert_array_equal(how_good.line_predict(weights, X), y)


# --- the best possible rule --------------------------------------------------------------------


def test_the_best_rule_knows_the_half_circles():
    # The top of the upper moon, the bottom of the lower one, and a tip of each inside the other.
    X = np.array([[0.0, 1.0], [1.0, -0.5], [1.0, 0.0], [0.0, 0.5]])
    np.testing.assert_array_equal(how_good.best_predict(X, 0.1), [0, 1, 0, 1])


def test_the_best_rule_treats_both_moons_alike():
    # Half a turn about (0.5, 0.25) carries one moon onto the other.
    X = np.random.default_rng(3).uniform([-1.5, -1.0], [2.5, 1.5], size=(3_000, 2))
    turned = np.array([1.0, 0.5]) - X
    answers = how_good.best_predict(X, 0.2)
    np.testing.assert_array_equal(how_good.best_predict(turned, 0.2), 1 - answers)


def test_the_best_rule_survives_far_points_and_refuses_no_noise():
    answers = how_good.best_predict(np.array([[-900.0, 900.0], [900.0, -900.0]]), 0.1)
    np.testing.assert_array_equal(answers, [0, 1])
    with pytest.raises(ValueError, match="needs a noise of at least"):
        how_good.best_predict(np.zeros((1, 2)), 1e-200)


@pytest.mark.parametrize("shift", [(0.05, 0.0), (0.0, 0.05), (-0.05, 0.0), (0.0, -0.05)])
def test_a_moved_rule_is_worse_than_the_best(shift):
    X, y = make_moons(40_000, 0.2, seed=4)
    best = np.sum(how_good.best_predict(X, 0.2) == y)
    assert best > np.sum(how_good.best_predict(X + shift, 0.2) == y)


# --- the comparison ----------------------------------------------------------------------------


def test_compare_counts_the_answers_of_all_three(ramp_model):
    # The ramp model answers class 1 where the first coordinate is not negative.
    X_train, y_train = make_moons(100, 0.1, seed=5)
    X_test, y_test = make_moons(40, 0.1, seed=6)
    split = (X_train, y_train, X_test, y_test)
    rows, same, line = how_good.compare(ramp_model, split, 0.1, n_fresh=500)
    assert list(rows) == ["training", "test", "new"]
    total, by_line, by_network, by_best = rows["test"]
    assert total == 40
    assert by_network == np.sum((X_test[:, 0] >= 0) == y_test)
    assert by_line == np.sum(how_good.line_predict(line, X_test) == y_test)
    assert by_best == np.sum(how_good.best_predict(X_test, 0.1) == y_test)
    X_new, _ = make_moons(500, 0.1, seed=how_good.FRESH_SEED)
    assert same == np.sum((X_new[:, 0] >= 0) == how_good.line_predict(line, X_new))


def test_bending_units_are_those_that_switch_among_the_points(ramp_model):
    # Hidden units 0 and 1 carry relu(x) and relu(-x); the other fourteen are always off.
    both_sides = np.array([[-1.0, 0.0], [1.0, 0.0]])
    assert how_good.bending_units(ramp_model, both_sides) == [(2, 0, 14), (2, 0, 14)]
    # With 1 point of 200 on the left, unit 0 counts as on and unit 1 as off.
    edge = np.ones((200, 2))
    edge[0, 0] = -1.0
    assert how_good.bending_units(ramp_model, edge) == [(0, 1, 15), (0, 1, 15)]


def test_the_new_points_are_not_the_training_points(tiny_run):
    X_train = tiny_run.split[0]
    X_new, _ = make_moons(1_000, 0.05, seed=how_good.FRESH_SEED)
    assert not {tuple(p) for p in X_train.tolist()} & {tuple(p) for p in X_new.tolist()}


def test_how_good_command(tiny_run, monkeypatch, capsys):
    monkeypatch.setattr(how_good, "FRESH_POINTS", 1_000)
    assert how_good.main(["--weights", str(tiny_run.weights_path)]) == 0
    out = capsys.readouterr().out
    assert "straight line" in out
    assert "hidden layer 2:" in out


def test_how_good_command_reports_a_missing_file_and_missing_noise(tmp_path, ramp_model, capsys):
    assert how_good.main(["--weights", str(tmp_path / "absent.npz")]) == 1
    assert capsys.readouterr().err.startswith("error: no weights file")

    X, y = make_moons(20, 0.0, seed=0)
    config = {"noise": 0.0, "n_samples": 20, "seed": 0, "epochs": 1}
    path = save_weights(tmp_path / "w.npz", ramp_model, (X, y, X, y), config)
    assert how_good.main(["--weights", str(path)]) == 1
    assert "needs a noise of at least 0.01" in capsys.readouterr().err


# --- the picture ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("row", "runs"),
    [
        ([0, 0, 0], []),
        ([1, 1, 1], [(0, 3)]),
        ([1, 0, 1], [(0, 1), (2, 1)]),
        ([0, 1, 1, 0, 1], [(1, 2), (4, 1)]),
    ],
)
def test_runs_of_ones(row, runs):
    assert draw_boundary.runs_of_ones(np.array(row)) == runs


def test_the_picture_shows_the_border_and_the_mistakes(ramp_model):
    # The ramp model changes its answer at 0. The second point is on the wrong side.
    X = np.array([[-0.5, 0.0], [0.5, 0.0], [1.0, 1.0]])
    text, wrong = draw_boundary.picture(ramp_model, X, np.array([0, 0, 1]))
    assert wrong == 1
    root = ElementTree.fromstring(text)
    space = "{http://www.w3.org/2000/svg}"
    assert len(root.findall(f"{space}circle")) == 3  # two points of class 0 and one ring
    path = root.find(f"{space}path").get("d")
    # Every row of the area starts at x = 0, which is 1.9 units or 380 pixels from the left.
    assert path.startswith("M380 0h580v4h-580z")
    assert path.count("M") == 175


def test_draw_command(tiny_run, tmp_path, capsys):
    out = tmp_path / "p.svg"
    arguments = ["--weights", str(tiny_run.weights_path), "--out", str(out)]
    assert draw_boundary.main(arguments) == 0
    assert "8 test points" in capsys.readouterr().out
    ElementTree.parse(out)
    assert draw_boundary.main([*arguments, "--points", "training"]) == 0
    assert "32 training points" in capsys.readouterr().out


def test_draw_command_refuses_other_endings_and_missing_files(tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        draw_boundary.main(["--out", "p.png"])
    assert exit_info.value.code == 2
    assert "must end in .svg" in capsys.readouterr().err
    arguments = ["--weights", str(tmp_path / "absent.npz"), "--out", str(tmp_path / "p.svg")]
    assert draw_boundary.main(arguments) == 1
    assert capsys.readouterr().err.startswith("error: no weights file")


@pytest.mark.parametrize(
    "content", [b"", b"<svg></svg>", b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 9 9">']
)
def test_draw_command_keeps_a_file_that_it_did_not_write(tiny_run, tmp_path, capsys, content):
    out = tmp_path / "logo.svg"
    out.write_bytes(content)
    with pytest.raises(SystemExit) as exit_info:
        draw_boundary.main(["--weights", str(tiny_run.weights_path), "--out", str(out)])
    assert exit_info.value.code == 2
    assert "is not a picture of this script" in capsys.readouterr().err
    assert out.read_bytes() == content


def test_draw_command_refuses_a_directory(tmp_path, capsys):
    (tmp_path / "folder.svg").mkdir()
    with pytest.raises(SystemExit) as exit_info:
        draw_boundary.main(["--out", str(tmp_path / "folder.svg")])
    assert exit_info.value.code == 2
    assert "is a directory" in capsys.readouterr().err


# --- the sweep -----------------------------------------------------------------------------------


def test_sweep_refuses_no_seeds(capsys):
    with pytest.raises(SystemExit) as exit_info:
        seed_sweep.main(["--seeds", "0"])
    assert exit_info.value.code == 2
    assert "--seeds must be at least 1" in capsys.readouterr().err
