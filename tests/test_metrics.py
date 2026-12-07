import math

import numpy as np
import pytest

from aegisml.metrics import evaluate, mae, nasa_score, r2, rmse


def test_nasa_perfect_prediction_is_zero():
    y = [10, 50, 120]
    assert nasa_score(y, y) == 0.0
    assert nasa_score(y, y, reduce="mean") == 0.0


def test_nasa_late_by_10_costs_e_minus_1():
    assert nasa_score([50], [60]) == pytest.approx(math.e - 1)


def test_nasa_early_by_13_costs_e_minus_1():
    assert nasa_score([50], [37]) == pytest.approx(math.e - 1)


def test_nasa_late_costs_more_than_early():
    late = nasa_score([50], [70])
    early = nasa_score([50], [30])
    assert late > early > 0


def test_nasa_sum_and_mean_and_clip():
    y, p = [50, 50], [60, 37]
    assert nasa_score(y, p, "sum") == pytest.approx(2 * (math.e - 1))
    assert nasa_score(y, p, "mean") == pytest.approx(math.e - 1)
    # Huge errors are clipped to |d| = 200 instead of overflowing.
    assert nasa_score([0], [1e6]) == pytest.approx(math.exp(20) - 1)
    with pytest.raises(ValueError):
        nasa_score(y, p, reduce="max")


def test_mae_rmse_hand_computed():
    # errors: +1, -2, +3, 0 -> |e| mean = 6/4; e^2 mean = 14/4
    y_true, y_pred = [3, 5, 2, 7], [4, 3, 5, 7]
    assert mae(y_true, y_pred) == pytest.approx(1.5)
    assert rmse(y_true, y_pred) == pytest.approx(math.sqrt(3.5))


def test_r2_hand_computed():
    # mean 2, SS_tot = 2; SS_res = 0.25 + 0 + 0.25 = 0.5 -> 1 - 0.5/2
    assert r2([1, 2, 3], [1.5, 2, 2.5]) == pytest.approx(0.75)
    assert np.isnan(r2([4, 4], [4, 5]))


def test_evaluate_keys_and_length_check():
    m = evaluate([1, 2, 3], [1, 2, 4])
    assert set(m) == {"n", "mae", "rmse", "r2", "nasa_sum", "nasa_mean"} and m["n"] == 3
    with pytest.raises(ValueError):
        evaluate([1, 2], [1])
