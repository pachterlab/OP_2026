"""The one normal-normal shrinkage function, and the drug-level entry point that calls it."""

import numpy as np
import pytest

from ping.predict import compute_eb_drug_effects
from ping.shrinkage import normal_normal_shrinkage


def _problem(seed=0, n=12, p=5):
    rng = np.random.default_rng(seed)
    effects = rng.normal(size=(n, p)) * np.array([2.0, 1.0, 0.5, 0.1, 0.0])
    sampling_var = rng.uniform(0.01, 0.2, size=(n, p))
    return effects, sampling_var


def test_formula():
    effects, sampling_var = _problem()
    shrunk, weights, prior_var = normal_normal_shrinkage(effects, sampling_var)
    expected_prior = np.maximum(effects.var(axis=0, ddof=1) - sampling_var.mean(axis=0), 0.0)
    np.testing.assert_allclose(prior_var, expected_prior)
    np.testing.assert_allclose(weights, expected_prior / (expected_prior + sampling_var))
    np.testing.assert_allclose(shrunk, weights * effects)
    assert prior_var[-1] == 0.0 and np.all(shrunk[:, -1] == 0.0)  # a feature with no effect is shrunk to zero


def test_prior_rows_set_the_prior_but_every_row_is_shrunk():
    effects, sampling_var = _problem()
    rows = np.arange(1, 8)
    shrunk, weights, prior_var = normal_normal_shrinkage(effects, sampling_var, prior_rows=rows)
    _, _, prior_sub = normal_normal_shrinkage(effects[rows], sampling_var[rows])
    np.testing.assert_allclose(prior_var, prior_sub)
    np.testing.assert_allclose(weights[0], prior_var / (prior_var + sampling_var[0]))


def test_shape_mismatch():
    with pytest.raises(ValueError):
        normal_normal_shrinkage(np.zeros((3, 2)), np.zeros((3, 3)))


def test_drug_entry_point_agrees_with_it():
    rng = np.random.default_rng(1)
    means = rng.normal(size=(7, 4))
    pooled_var = rng.uniform(0.5, 1.5, size=4)
    n_cells = rng.integers(50, 300, size=7).astype(float)
    raw = means - means[0]
    sampling_var = pooled_var[None, :] * (1 / n_cells + 1 / n_cells[0])[:, None]
    eb, _, _ = normal_normal_shrinkage(raw, sampling_var, prior_rows=np.arange(1, 7))

    drugs = [f"d{i}" for i in range(1, 7)]
    rows = [dict(drug=d, response=raw[i], n=n_cells[i], reference_factor=1 / n_cells[0])
            for i, d in enumerate(drugs, start=1)]
    by_drug, _, _ = compute_eb_drug_effects(rows, drugs, pooled_var, ctrl_n=1.0)
    np.testing.assert_allclose(np.vstack([by_drug[d] for d in drugs]), eb[1:], rtol=1e-12)
