"""Tests for the shared metric and serialization helpers in ping.metrics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ping.metrics import (
    clean_json,
    cosine,
    global_r2,
    pearson,
    relative_residual_norm,
    require_finite,
    vector_r2,
)


class TestCosine:
    def test_identical_vectors(self):
        x = np.array([1.0, 2.0, 3.0])
        assert cosine(x, x) == pytest.approx(1.0)

    def test_opposite_vectors(self):
        x = np.array([1.0, 2.0, 3.0])
        assert cosine(x, -x) == pytest.approx(-1.0)

    def test_scale_invariant(self):
        x = np.array([1.0, -2.0, 0.5])
        y = np.array([0.3, 0.1, -4.0])
        assert cosine(x, y) == pytest.approx(cosine(10.0 * x, 0.5 * y))

    def test_zero_vector_is_nan(self):
        assert math.isnan(cosine(np.zeros(3), np.array([1.0, 0.0, 0.0])))

    def test_ignores_entries_nonfinite_in_either_input(self):
        x = np.array([1.0, 2.0, np.nan])
        y = np.array([1.0, 2.0, 100.0])
        # Restricted to the finite-overlap [1, 2] vs [1, 2] -> perfectly aligned.
        assert cosine(x, y) == pytest.approx(1.0)


class TestPearson:
    def test_perfect_positive_correlation(self):
        assert pearson(np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 6.0])) == pytest.approx(1.0)

    def test_constant_vector_is_zero(self):
        assert pearson(np.array([1.0, 1.0, 1.0]), np.array([1.0, 2.0, 3.0])) == 0.0

    def test_fewer_than_two_finite_pairs_is_nan(self):
        assert math.isnan(pearson(np.array([1.0, np.nan]), np.array([1.0, 2.0])))


class TestRelativeResidualNorm:
    def test_perfect_prediction(self):
        x = np.array([3.0, 4.0])
        assert relative_residual_norm(x, x) == pytest.approx(0.0)

    def test_zero_observed_is_nan(self):
        assert math.isnan(relative_residual_norm(np.zeros(3), np.array([1.0, 0.0, 0.0])))


class TestR2:
    def test_vector_r2_perfect(self):
        y = np.array([1.0, 2.0, 5.0])
        assert vector_r2(y, y) == pytest.approx(1.0)

    def test_vector_r2_constant_target_is_nan(self):
        assert math.isnan(vector_r2(np.array([2.0, 2.0]), np.array([1.0, 3.0])))

    def test_global_r2_perfect(self):
        observed = np.array([[1.0, 2.0], [3.0, 4.0]])
        assert global_r2(observed, observed) == pytest.approx(1.0)


class TestRequireFinite:
    def test_passes_on_finite(self):
        require_finite("ok", np.array([1.0, 2.0]))

    def test_raises_on_nonfinite(self):
        with pytest.raises(FloatingPointError):
            require_finite("bad", np.array([1.0, np.inf]))


class TestCleanJson:
    def test_numpy_scalars_become_python_scalars(self):
        out = clean_json({"i": np.int64(3), "f": np.float64(1.5)})
        assert out == {"i": 3, "f": 1.5}
        assert isinstance(out["i"], int) and isinstance(out["f"], float)

    def test_nonfinite_floats_become_none(self):
        assert clean_json(float("nan")) is None
        assert clean_json(np.float64("inf")) is None

    def test_tuples_become_lists_and_recurse(self):
        assert clean_json((np.int64(1), 2)) == [1, 2]

    def test_dict_keys_coerced_to_str(self):
        assert clean_json({1: "a"}) == {"1": "a"}
