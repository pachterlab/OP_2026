"""Shared definitions the benchmark code and notebooks call instead of keeping their own copies."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from ping.fit import normalize_matrix
from ping.metrics import pooled_rrmse, relative_residual_norm, strong_effect_mask
from ping.predict.pair_model import PairModelFit

ROOT = Path(__file__).resolve().parents[1]


def test_pooled_rrmse_equals_rrmse_of_stacked_responses():
    rng = np.random.default_rng(0)
    observed, predicted = rng.normal(size=(7, 5)), rng.normal(size=(7, 5))
    from_norms = pooled_rrmse(np.linalg.norm(observed, axis=1), np.linalg.norm(observed - predicted, axis=1))
    assert from_norms == pytest.approx(relative_residual_norm(observed, predicted), rel=1e-12)


def test_pooled_rrmse_skips_non_finite_and_handles_empty():
    assert pooled_rrmse([3.0, np.nan, 4.0], [0.0, 1.0, 5.0]) == pytest.approx(1.0)
    assert np.isnan(pooled_rrmse([], []))
    assert np.isnan(pooled_rrmse([0.0, 0.0], [1.0, 2.0]))


def test_strong_effect_mask_is_at_least_the_median():
    assert strong_effect_mask([1.0, 2.0, 3.0, 4.0]).tolist() == [False, False, True, True]
    assert strong_effect_mask([1.0, 2.0, 3.0]).tolist() == [False, True, True]


def test_predict_takes_outside_single_effects():
    d = {"a": np.array([1.0, 0.0]), "b": np.array([0.0, 2.0])}
    fit = PairModelFit(d, 0.5, {"a": np.array([0.1, 0.1])}, 0.3, 0.0, 0.5)
    np.testing.assert_allclose(fit.predict([("a", "b")]), [[0.6, 1.1]])
    new = {**d, "c": np.array([2.0, 2.0])}
    np.testing.assert_allclose(fit.predict([("a", "c")], single_effects=new), [[1.6, 1.1]])
    with pytest.raises(KeyError):
        fit.predict([("a", "c")])


def test_script_logcp10k_matches_core():
    """scripts/sparse_utils.logcp10k (kept for environments without ping) is the core normalization."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from sparse_utils import logcp10k

    rng = np.random.default_rng(1)
    counts = sp.csr_matrix(rng.poisson(0.3, size=(40, 25)).astype(float))
    counts[3] = 0  # a cell with no counts
    counts.eliminate_zeros()
    ours = logcp10k(counts)
    core = normalize_matrix(counts, "logcp10k", keep_sparse=True)
    assert (ours != core).nnz == 0
    np.testing.assert_array_equal(normalize_matrix(counts, "logcp10k"), core.toarray())
