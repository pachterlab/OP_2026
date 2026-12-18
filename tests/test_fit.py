"""Tests for core math functions in ping.fit."""

from __future__ import annotations

import numpy as np
import pytest

from ping.fit import (
    add_ridge,
    control_relative_rows,
    graphical_lasso_precision,
    normal_normal_eb_relative_effects,
    partial_correlation,
    stable_inverse,
    symmetric_psd_square_root,
    estimate_precision,
)


# ---------------------------------------------------------------------------
# partial_correlation
# ---------------------------------------------------------------------------

class TestPartialCorrelation:
    def test_symmetric(self):
        precision = np.array([[2.0, -0.5, 0.3], [-0.5, 2.0, -0.4], [0.3, -0.4, 2.0]])
        result = partial_correlation(precision)
        np.testing.assert_allclose(result, result.T, atol=1e-12)

    def test_zero_diagonal(self):
        precision = np.array([[2.0, -0.5], [-0.5, 2.0]])
        result = partial_correlation(precision)
        assert result[0, 0] == 0.0
        assert result[1, 1] == 0.0

    def test_values_in_range(self):
        precision = np.array([[3.0, -1.0, 0.5], [-1.0, 3.0, -0.8], [0.5, -0.8, 3.0]])
        result = partial_correlation(precision)
        assert np.all(result >= -1.0 - 1e-10)
        assert np.all(result <= 1.0 + 1e-10)

    def test_known_value(self):
        # 2x2: precision [[a, b], [b, a]] → partial corr = -b/a
        a, b = 2.0, -0.6
        precision = np.array([[a, b], [b, a]])
        result = partial_correlation(precision)
        expected_off = -b / a
        np.testing.assert_allclose(result[0, 1], expected_off, atol=1e-12)
        np.testing.assert_allclose(result[1, 0], expected_off, atol=1e-12)

    def test_raises_non_positive_diagonal(self):
        precision = np.array([[2.0, -0.5], [-0.5, -1.0]])  # negative diagonal
        with pytest.raises(ValueError, match="non-positive diagonal"):
            partial_correlation(precision)

    def test_identity_gives_zero_offdiag(self):
        result = partial_correlation(np.eye(4))
        np.testing.assert_allclose(result, 0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# add_ridge
# ---------------------------------------------------------------------------

class TestAddRidge:
    def test_adds_scaled_identity(self):
        cov = np.diag([2.0, 4.0, 6.0])
        ridge = 0.1
        result, details = add_ridge(cov, ridge)
        median_diag = float(np.median(np.diag(cov)))
        expected = cov + np.eye(3) * ridge * median_diag
        np.testing.assert_allclose(result, expected, atol=1e-12)
        assert details["ridge"] == ridge
        assert details["ridge_scale"] == pytest.approx(median_diag)

    def test_zero_ridge_no_change(self):
        cov = np.array([[3.0, 0.5], [0.5, 2.0]])
        result, _ = add_ridge(cov, 0.0)
        np.testing.assert_allclose(result, cov, atol=1e-12)

    def test_non_positive_median_diagonal_fallback(self):
        # All zeros diagonal: diag_scale should fall back to 1.0
        cov = np.zeros((3, 3))
        result, details = add_ridge(cov, 0.5)
        np.testing.assert_allclose(result, np.eye(3) * 0.5, atol=1e-12)
        assert details["ridge_scale"] == 1.0


# ---------------------------------------------------------------------------
# stable_inverse
# ---------------------------------------------------------------------------

class TestStableInverse:
    def test_near_identity(self):
        a = np.eye(4) + 0.05 * np.ones((4, 4))
        result = stable_inverse(a)
        np.testing.assert_allclose(a @ result, np.eye(4), atol=1e-10)

    def test_singular_returns_finite(self):
        a = np.ones((3, 3))  # rank-1, singular
        result = stable_inverse(a)
        assert np.all(np.isfinite(result))

    def test_right_inverse_for_invertible(self):
        rng = np.random.default_rng(0)
        a = rng.standard_normal((5, 5))
        a = a.T @ a + np.eye(5)  # make PD
        result = stable_inverse(a)
        np.testing.assert_allclose(a @ result, np.eye(5), atol=1e-10)


# ---------------------------------------------------------------------------
# symmetric_psd_square_root
# ---------------------------------------------------------------------------

class TestSymmetricPsdSquareRoot:
    def test_roundtrip_psd(self):
        rng = np.random.default_rng(1)
        a = rng.standard_normal((5, 5))
        psd = a.T @ a + np.eye(5)  # PD
        root = symmetric_psd_square_root(psd)
        np.testing.assert_allclose(root @ root, psd, atol=1e-10)

    def test_handles_zero_eigenvalue(self):
        # rank-deficient PSD: one eigenvalue is 0
        v = np.array([1.0, 1.0, 0.0, 0.0]) / np.sqrt(2)
        psd = np.outer(v, v) * 2.0 + np.diag([0.0, 0.0, 1.0, 1.0])
        root = symmetric_psd_square_root(psd)
        assert np.all(np.isfinite(root))
        # root @ root should still ≈ psd
        np.testing.assert_allclose(root @ root, psd, atol=1e-10)

    def test_identity_gives_identity(self):
        root = symmetric_psd_square_root(np.eye(4))
        np.testing.assert_allclose(root, np.eye(4), atol=1e-12)


# ---------------------------------------------------------------------------
# estimate_precision
# ---------------------------------------------------------------------------

class TestEstimatePrecision:
    """Each shrinkage path should return a finite, symmetric covariance and precision."""

    def _check_outputs(self, cov, prec, details):
        assert np.all(np.isfinite(cov)), "covariance has non-finite values"
        assert np.all(np.isfinite(prec)), "precision has non-finite values"
        np.testing.assert_allclose(cov, cov.T, atol=1e-12)
        np.testing.assert_allclose(prec, prec.T, atol=1e-12)
        assert "method" in details

    def _samples(self, n: int = 30, p: int = 5, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.standard_normal((n, p))

    def test_ledoit_wolf(self):
        samples = self._samples()
        cov, prec, details = estimate_precision(samples, "ledoit-wolf", ridge=0.0, glasso_cv_folds=5)
        self._check_outputs(cov, prec, details)
        assert "ledoit_wolf_shrinkage" in details

    def test_oas(self):
        samples = self._samples()
        cov, prec, details = estimate_precision(samples, "oas", ridge=0.0, glasso_cv_folds=5)
        self._check_outputs(cov, prec, details)
        assert "oas_shrinkage" in details

    def test_graphical_lasso_cv(self):
        samples = self._samples(n=40, p=4)
        cov, prec, details = estimate_precision(samples, "graphical-lasso-cv", ridge=0.0, glasso_cv_folds=5)
        self._check_outputs(cov, prec, details)

    def test_glasso_fallback_on_tiny_n(self):
        # n=2, glasso_cv_folds=5 → cv_folds clamped to 2 → falls back to ledoit-wolf
        samples = self._samples(n=2, p=4)
        cov, prec, details = estimate_precision(samples, "graphical-lasso-cv", ridge=0.0, glasso_cv_folds=5)
        self._check_outputs(cov, prec, details)
        assert details.get("fallback") == "ledoit-wolf"

    def test_none_with_ridge(self):
        samples = self._samples()
        cov, prec, details = estimate_precision(samples, "none", ridge=0.1, glasso_cv_folds=5)
        self._check_outputs(cov, prec, details)

    def test_raises_on_single_sample(self):
        samples = self._samples(n=1)
        with pytest.raises(ValueError, match="at least two"):
            estimate_precision(samples, "ledoit-wolf", ridge=0.0, glasso_cv_folds=5)


# ---------------------------------------------------------------------------
# control_relative_rows
# ---------------------------------------------------------------------------

class TestBatchRelativeRows:
    def test_no_batch_subtracts_control_mean(self):
        matrix = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        control_rows = [0]
        result, label = control_relative_rows(matrix, control_rows, condition_batch=None)
        # Row 0 should now be zero
        np.testing.assert_allclose(result[0], [0.0, 0.0], atol=1e-12)
        assert label == "global_control_average"

    def test_no_batch_multiple_controls(self):
        matrix = np.array([[1.0, 2.0], [3.0, 2.0], [5.0, 6.0]])
        control_rows = [0, 1]
        result, _ = control_relative_rows(matrix, control_rows, condition_batch=None)
        # Controls' mean should be zero in the result
        control_mean_after = result[[0, 1]].mean(axis=0)
        np.testing.assert_allclose(control_mean_after, [0.0, 0.0], atol=1e-12)

    def test_batch_matched_subtraction(self):
        # Two batches, each with their own control
        matrix = np.array([
            [1.0, 0.0],  # idx 0: control, batch A
            [2.0, 1.0],  # idx 1: batch A
            [5.0, 0.0],  # idx 2: control, batch B
            [6.0, 2.0],  # idx 3: batch B
        ])
        control_rows = [0, 2]
        condition_batch = np.array(["A", "A", "B", "B"])
        result, label = control_relative_rows(matrix, control_rows, condition_batch)
        # idx 1: subtracted batch A control (row 0) → [2-1, 1-0] = [1, 1]
        np.testing.assert_allclose(result[1], [1.0, 1.0], atol=1e-12)
        # idx 3: subtracted batch B control (row 2) → [6-5, 2-0] = [1, 2]
        np.testing.assert_allclose(result[3], [1.0, 2.0], atol=1e-12)
        assert label == "batch_matched_control_average"

    def test_batch_missing_control_falls_back_to_global(self):
        matrix = np.array([
            [1.0, 0.0],  # idx 0: control, batch A
            [3.0, 2.0],  # idx 1: batch B (no batch-B control)
        ])
        control_rows = [0]
        condition_batch = np.array(["A", "B"])
        result, _ = control_relative_rows(matrix, control_rows, condition_batch)
        # idx 1 has no batch-B control → uses global control (row 0)
        np.testing.assert_allclose(result[1], [2.0, 2.0], atol=1e-12)


# ---------------------------------------------------------------------------
# normal_normal_eb_relative_effects
# ---------------------------------------------------------------------------

class TestNormalNormalEb:
    def _call(self, gaussian_model):
        gm = gaussian_model
        return normal_normal_eb_relative_effects(
            x=gm["cells"],
            means=gm["condition_means"],
            relative_means=gm["relative_means"],
            condition_index=gm["condition_index"],
            control_rows=gm["control_rows"],
            condition_batch=None,
        )

    def test_weights_in_unit_interval(self, gaussian_model):
        _, weights, _, _, _ = self._call(gaussian_model)
        assert np.all(weights >= 0.0 - 1e-12)
        assert np.all(weights <= 1.0 + 1e-12)

    def test_output_is_finite(self, gaussian_model):
        shrunk, weights, posterior_var, _, details = self._call(gaussian_model)
        assert np.all(np.isfinite(shrunk))
        assert np.all(np.isfinite(weights))
        assert np.all(np.isfinite(posterior_var))

    def test_shrunk_magnitude_leq_original(self, gaussian_model):
        gm = gaussian_model
        shrunk, weights, _, _, _ = self._call(gaussian_model)
        # weights ∈ [0, 1] so |shrunk| ≤ |relative_means| element-wise
        np.testing.assert_array_less(
            np.abs(shrunk) - 1e-10,
            np.abs(gm["relative_means"]) + 1e-10,
        )

    def test_zero_prior_gives_zero_weights(self):
        # All perturbations have the exact same effect → zero cross-condition variance
        # → prior_var = 0 → weights = 0 → shrunk = 0
        n_conditions, n_programs = 6, 4
        means = np.zeros((n_conditions, n_programs))
        means[1:] = 1.0  # identical non-zero effect
        relative_means = means - means[0]
        n_cells = 10
        rng = np.random.default_rng(3)
        cells = rng.standard_normal((n_cells * n_conditions, n_programs)) * 0.01
        for i in range(n_conditions):
            cells[i * n_cells:(i + 1) * n_cells] += means[i]
        condition_index = np.repeat(np.arange(n_conditions), n_cells)
        shrunk, weights, posterior_var, _, _ = normal_normal_eb_relative_effects(
            x=cells,
            means=means,
            relative_means=relative_means,
            condition_index=condition_index,
            control_rows=[0],
            condition_batch=None,
        )
        # weights should be near zero (prior_var = 0)
        np.testing.assert_allclose(weights, 0.0, atol=1e-6)
        # posterior_var = weights * sampling_var, so it collapses to zero too
        np.testing.assert_allclose(posterior_var, 0.0, atol=1e-6)

    def test_single_perturbation_condition_no_crash(self):
        # n=2 conditions: 1 control + 1 perturbation → effect_rows.size < 2 edge case
        n_programs = 4
        means = np.array([[0.0] * n_programs, [1.0] * n_programs])
        relative_means = means - means[0]
        n_cells = 15
        rng = np.random.default_rng(5)
        cells = rng.standard_normal((n_cells * 2, n_programs))
        for i in range(2):
            cells[i * n_cells:(i + 1) * n_cells] += means[i]
        condition_index = np.repeat(np.arange(2), n_cells)
        shrunk, weights, posterior_var, _, details = normal_normal_eb_relative_effects(
            x=cells,
            means=means,
            relative_means=relative_means,
            condition_index=condition_index,
            control_rows=[0],
            condition_batch=None,
        )
        assert np.all(np.isfinite(shrunk))
        assert np.all(np.isfinite(weights))
        assert np.all(np.isfinite(posterior_var))

    def test_details_keys_present(self, gaussian_model):
        _, _, _, _, details = self._call(gaussian_model)
        for key in ("method", "mean_shrinkage_weight", "median_shrinkage_weight"):
            assert key in details

    def test_posterior_variance_valid(self, gaussian_model):
        # Posterior variance = weights * sampling_var: same shape as the shrunken
        # effects, non-negative, and consistent with the reported summary sd.
        shrunk, weights, posterior_var, _, details = self._call(gaussian_model)
        assert posterior_var.shape == shrunk.shape
        assert np.all(np.isfinite(posterior_var))
        assert np.all(posterior_var >= 0.0 - 1e-12)
        # zero shrinkage weight ⇒ zero posterior variance (fully shrunk to prior)
        assert np.all(posterior_var[weights <= 1e-12] <= 1e-12)
        np.testing.assert_allclose(
            details["mean_posterior_sd"], float(np.mean(np.sqrt(posterior_var))), rtol=1e-6
        )


class TestGraphicalLassoPrecision:
    def test_returns_symmetric_precision_of_expected_shape(self):
        rng = np.random.default_rng(0)
        samples = rng.standard_normal((80, 4))
        precision = graphical_lasso_precision(samples, alpha=0.1)
        assert precision.shape == (4, 4)
        assert np.allclose(precision, precision.T, atol=1e-8)

    def test_falls_back_to_finite_estimate_on_failure(self):
        # Fewer samples than features drives the graphical lasso to fail; the
        # Ledoit-Wolf fallback must still return a finite precision matrix.
        samples = np.array([[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]])
        precision = graphical_lasso_precision(samples, alpha=0.5)
        assert precision.shape == (4, 4)
        assert np.all(np.isfinite(precision))


class TestMajorityBatch:
    """ping.fit assigns a multi-batch condition the batch holding
    most of its cells (ties -> smallest label), matching the predict side."""

    def test_majority_wins(self):
        from ping.fit.app import majority_batch
        import pandas as pd

        assert majority_batch(pd.Series(["b", "a", "b", "b", "a"])) == "b"

    def test_tie_breaks_to_smallest_label(self):
        from ping.fit.app import majority_batch
        import pandas as pd

        assert majority_batch(pd.Series(["b", "a"])) == "a"

    def test_matches_predict_side_rule(self):
        from ping.fit.app import majority_batch
        import numpy as np

        values = np.array(["z", "z", "m", "m", "m", "a"])
        vals, counts = np.unique(values, return_counts=True)
        assert majority_batch(values) == vals[np.argmax(counts)]


class TestMonotoneFits:
    """The two shape-constrained fits behind PING's gene weights (ping.fit.programs)."""

    def test_nonincreasing_median_fit(self):
        from ping.fit.programs import nonincreasing_median_fit

        np.testing.assert_array_equal(nonincreasing_median_fit(np.array([5.0, 4.0, 3.0])), [5.0, 4.0, 3.0])
        np.testing.assert_array_equal(nonincreasing_median_fit(np.array([1.0, 9.0, 2.0])), [5.0, 5.0, 2.0])
        rng = np.random.default_rng(0)
        x = np.linspace(0.0, 1.0, 3000)
        truth = -2.0 * x
        y = truth + rng.standard_t(3, size=x.size) * 0.1  # heavy tails: a median fit is not thrown by them
        fit = nonincreasing_median_fit(y)
        assert np.all(np.diff(fit) <= 0)
        assert np.median(np.abs(fit - truth)) < 0.03
        # no other non-increasing sequence nearby has a smaller summed absolute deviation
        cost = np.abs(y - fit).sum()
        assert cost <= np.abs(y - truth).sum()
        assert cost <= np.abs(y - (fit + 0.01)).sum() and cost <= np.abs(y - (fit - 0.01)).sum()

    def test_falling_then_rising_fit(self):
        from ping.fit.programs import falling_then_rising_fit

        rng = np.random.default_rng(1)
        x = np.linspace(-1.0, 0.5, 2000)
        truth = x**2
        fit, turn = falling_then_rising_fit(truth + rng.normal(0.0, 0.05, size=x.size))
        assert np.all(np.diff(fit[:turn]) <= 1e-12) and np.all(np.diff(fit[turn:]) >= -1e-12)
        assert abs(x[turn] - 0.0) < 0.2
        assert np.sqrt(np.mean((fit - truth) ** 2)) < 0.03
        # a sequence that only falls has its turn at the end
        fit, turn = falling_then_rising_fit(np.array([4.0, 3.0, 3.5, 1.0]))
        assert turn >= 3  # the last value alone fits either branch
        np.testing.assert_allclose(fit, [4.0, 3.25, 3.25, 1.0])


def _planted_counts(seed: int = 2, n_cells: int = 1500, n_genes: int = 1200, n_planted: int = 120):
    """Negative-binomial counts with one dispersion for most genes and ``n_planted`` genes driven by four hidden
    cell programs (30 genes each), plus five genes expressed in only three cells."""
    rng = np.random.default_rng(seed)
    mu = np.exp(rng.uniform(-1.5, 2.5, size=n_genes))
    activity = rng.gamma(0.4, 2.5, size=(n_cells, 4))
    rate = np.tile(mu, (n_cells, 1))
    planted = np.arange(5, 5 + n_planted)
    for k in range(4):
        members = planted[k::4]
        rate[:, members] *= (0.2 + activity[:, [k]])
    counts = rng.negative_binomial(8.0, 8.0 / (8.0 + rate)).astype(float)
    counts[:, :5] = 0.0
    counts[:3, :5] = 1.0
    return counts, planted


class TestGeneProgramWeights:
    """PING's gene weights for program discovery (ping.fit.gene_program_weights)."""

    def test_chunked_moments_equal_whole_and_prevalence_is_respected(self):
        import scipy.sparse as sp

        from ping.fit import cp10k_gene_moments, gene_program_weights

        counts, _ = _planted_counts()
        n_cells = len(counts)
        whole = gene_program_weights(*cp10k_gene_moments(sp.csr_matrix(counts)), n_cells, 10)
        parts = [cp10k_gene_moments(sp.csr_matrix(counts[i:i + 128])) for i in range(0, n_cells, 128)]
        chunked = gene_program_weights(*(sum(p[k] for p in parts) for k in range(3)), n_cells, 10)
        np.testing.assert_array_equal(whole[0] > 0, chunked[0] > 0)
        np.testing.assert_allclose(whole[0], chunked[0], rtol=1e-6, atol=1e-9)
        assert np.all(whole[0][:5] == 0) and whole[1]["matched_deviation"][:5].isna().all()
        assert whole[2]["n_prevalent"] == counts.shape[1] - 5

    def test_keeps_planted_genes_and_few_others(self):
        from ping.fit import cp10k_gene_moments, gene_program_weights

        counts, planted = _planted_counts()
        weight, table, meta = gene_program_weights(*cp10k_gene_moments(counts), len(counts), 10)
        kept = np.flatnonzero(weight > 0)
        assert len(set(kept) & set(planted)) >= 0.9 * len(planted)
        assert len(set(kept) - set(planted)) <= 0.15 * len(kept)  # nominal false-discovery rate 5%
        assert np.all((weight >= 0) & (weight < 1))
        assert meta["n_genes_weighted"] == len(kept) and np.isfinite(meta["gene_weight_deviation_threshold"])
        np.testing.assert_array_equal(table["weight"].to_numpy(), weight)

    def test_mirror_null_threshold(self):
        from ping.fit.programs import mirror_null_threshold

        rng = np.random.default_rng(0)
        null = rng.normal(size=4000)
        assert mirror_null_threshold(null, 0.05) > 3.0  # nothing but scatter: (almost) nothing passes
        signal = np.concatenate([null, rng.normal(8.0, 0.5, size=400)])
        threshold = mirror_null_threshold(signal, 0.05)
        assert 1.0 < threshold < 6.0
        assert np.sum(null >= threshold) <= 0.1 * np.sum(signal >= threshold)


class TestGeneProgramDiscovery:
    def _args(self, **overrides):
        import argparse

        base = dict(n_programs=4, nmf_restarts=5, nmf_max_iter=200, nmf_seed=0,
                    nmf_balance_cols=None)
        return argparse.Namespace(**{**base, **overrides})

    def test_recovers_planted_programs_and_sparse_equals_dense(self):
        import pandas as pd
        import scipy.sparse as sp

        from ping.fit import compute_gene_program_scores

        counts, planted = _planted_counts()
        logged = np.log1p(counts / counts.sum(axis=1, keepdims=True) * 1e4)
        obs = pd.DataFrame(index=[f"c{i}" for i in range(len(counts))])
        scores, basis, table = compute_gene_program_scores(logged, counts, obs, self._args())
        assert scores.shape == (len(counts), 4) and np.all(np.isfinite(scores))
        assert np.all((basis.components > 0).sum(axis=0) <= 1)
        # each planted block (planted[k::4]) lands almost entirely in one program
        label = np.full(counts.shape[1], -1)
        loaded = basis.components.max(axis=0) > 0
        label[basis.genes[loaded]] = basis.components.argmax(axis=0)[loaded]
        for k in range(4):
            members = label[planted[k::4]]
            members = members[members >= 0]
            assert np.bincount(members).max() >= 0.9 * len(members)
        sparse_scores, sparse_basis, _ = compute_gene_program_scores(
            sp.csr_matrix(logged), sp.csr_matrix(counts), obs, self._args())
        np.testing.assert_allclose(sparse_basis.components, basis.components, atol=1e-8)
        np.testing.assert_allclose(sparse_scores, scores, atol=1e-6)

    def test_scores_match_formula_and_basis_round_trips(self, tmp_path):
        import pandas as pd

        from ping.fit import (
            compute_gene_program_scores,
            project_program_scores,
            read_program_basis,
            write_gene_program_outputs,
        )

        counts, _ = _planted_counts()
        logged = np.log1p(counts / counts.sum(axis=1, keepdims=True) * 1e4)
        obs = pd.DataFrame(index=[f"c{i}" for i in range(len(counts))])
        scores, basis, table = compute_gene_program_scores(logged, counts, obs, self._args())
        explicit = ((logged[:, basis.genes] - basis.center) / basis.scale) @ basis.components.T
        np.testing.assert_allclose(scores, explicit, atol=1e-9)

        names = [f"G{i}" for i in range(counts.shape[1])]
        programs = [f"P{i + 1:02d}" for i in range(4)]
        write_gene_program_outputs(tmp_path, basis, names, programs, top_n=5, gene_table=table)
        loadings = pd.read_csv(tmp_path / "gene_program_loadings.csv", index_col=0)
        assert list(loadings.index) == programs and loadings.shape[1] == len(basis.genes)
        weights = pd.read_csv(tmp_path / "gene_program_weights.csv", index_col=0)
        assert list(weights.index) == names and set(loadings.columns) == set(weights.index[weights["weight"] > 0])
        # a response delta projects with scale and loadings alone (the centre cancels)
        delta = logged[:50].mean(axis=0) - logged[50:100].mean(axis=0)
        scale = pd.read_csv(tmp_path / "gene_nmf_scale.csv", index_col=0)["scale"]
        projected = (pd.Series(delta, index=names)[loadings.columns] / scale[loadings.columns]) @ loadings.T
        np.testing.assert_allclose(projected, scores[:50].mean(axis=0) - scores[50:100].mean(axis=0), atol=1e-9)
        # reading the basis back against a permuted gene order reproduces the scores
        order = np.random.default_rng(0).permutation(counts.shape[1])
        reread = read_program_basis(tmp_path, [names[i] for i in order])
        np.testing.assert_allclose(project_program_scores(logged[:, order], reread), scores, atol=1e-9)
        with pytest.raises(SystemExit):
            write_gene_program_outputs(tmp_path, basis, names, programs, top_n=5)


def test_nmf_rank_runs_end_to_end(tmp_path, monkeypatch):
    """ping-nmf-rank fits every rank on the weighted matrix and selects the number of programs."""
    import json
    import sys

    import anndata as ad
    import pandas as pd

    import ping.nmf_rank as nmf_rank

    counts, _ = _planted_counts()
    ad.AnnData(X=counts, var=pd.DataFrame(index=[f"G{i}" for i in range(counts.shape[1])])).write_h5ad(
        tmp_path / "x.h5ad")
    monkeypatch.setattr(sys, "argv", [
        "nmf_rank", "--input", str(tmp_path / "x.h5ad"), "--output-dir", str(tmp_path / "out"),
        "--max-rank", "8", "--normalization", "logcp10k", "--nmf-restarts", "3", "--max-threads", "1",
        "--figure-format", "png",
    ])
    nmf_rank.main()
    summary = json.loads((tmp_path / "out" / "rank_selection.json").read_text())
    rows = summary["ranks"]
    assert [r["rank"] for r in rows] == list(range(2, 9))
    energies = [r["explained_energy"] for r in rows]
    assert all(b >= a for a, b in zip(energies, energies[1:])) and 0 < energies[0] <= energies[-1] <= 1
    assert all(r["excess"] == pytest.approx(r["explained_energy"] - r["independent_genes_energy"], abs=2e-6)
               for r in rows)
    assert all(0 < r["restart_agreement"] <= 1 for r in rows)
    assert 2 <= summary["selected_rank"] <= summary["max_excess_rank"] <= 8
    assert (tmp_path / "out" / "rank_selection.png").exists()


def test_select_program_rank_is_the_smallest_rank_within_the_start_scatter_of_the_peak():
    from ping.nmf_rank import select_program_rank

    ranks = [2, 3, 4, 5, 6]
    share = np.full(20, 0.05)  # reference: 0.05 per program
    # Best energies 0.30, 0.50, 0.58, 0.635, 0.66 -> excess 0.20, 0.35, 0.38, 0.385, 0.36: peak at rank 5.
    best = np.array([0.30, 0.50, 0.58, 0.635, 0.66])
    spread = np.array([0.0, -0.02])  # two starts per rank; sd over starts = 0.02 / sqrt(2) ~ 0.0141
    choice = select_program_rank(ranks, best[:, None] + spread[None, :], share)
    assert choice["max_excess_rank"] == 5
    assert choice["tolerance"] == pytest.approx(0.02 / np.sqrt(2))
    assert choice["selected_rank"] == 4  # 0.38 is within 0.0141 of 0.385; rank 3 (0.35) is not
    np.testing.assert_allclose(choice["excess"], [0.20, 0.35, 0.38, 0.385, 0.36])
    # A worse best start at a larger rank does not lower the envelope.
    dipped = best.copy()
    dipped[4] = 0.60
    assert select_program_rank(ranks, dipped[:, None] + spread[None, :], share)["explained_energy"][4] == 0.635


def test_network_data_defaults_to_cell_residuals(monkeypatch):
    """The network precision is estimated from within-condition cell residuals by default, so Omega is the inverse
    of the pooled within-condition covariance that defines the Gaussian natural parameters."""
    import sys

    from ping.fit.args import parse_args

    monkeypatch.setattr(sys, "argv", ["ping-fit", "--input", "x.h5ad", "--output-dir", "out"])
    assert parse_args().network_data == "cell-residuals"


# ---------------------------------------------------------------------------
# batch_control_rows: controls matched by the batch of their cells
# ---------------------------------------------------------------------------

class TestBatchControlRows:
    def _data(self):
        # condition 0 = control with cells in batches a and b; conditions 1, 2 = treated, one batch each
        x = np.array([[0.0], [2.0], [10.0], [12.0], [5.0], [5.0], [20.0], [20.0]])
        condition_index = np.array([0, 0, 0, 0, 1, 1, 2, 2])
        cell_batch = np.array(["a", "a", "b", "b", "a", "a", "b", "b"], dtype=object)
        means = np.vstack([x[condition_index == i].mean(axis=0) for i in range(3)])
        return x, condition_index, cell_batch, means

    def test_multi_batch_control_is_split_by_batch(self):
        from ping.fit import batch_control_rows

        x, condition_index, cell_batch, means = self._data()
        extended, n_cells, rows = batch_control_rows(x, condition_index, cell_batch, [0], means)
        assert extended.shape[0] == 5 and n_cells.tolist() == [4, 2, 2, 2, 2]
        condition_batch = np.array(["a", "a", "b"], dtype=object)  # the control's majority batch ties to "a"
        relative, mode = control_relative_rows(extended, [0], condition_batch, rows)
        assert mode == "batch_matched_control_average"
        # treated condition 1 (batch a) against the control's batch-a cells (mean 1); condition 2 against batch b (11)
        np.testing.assert_allclose(relative[1], [4.0])
        np.testing.assert_allclose(relative[2], [9.0])
        assert relative.shape[0] == 3

    def test_single_batch_controls_reuse_their_rows(self):
        from ping.fit import batch_control_rows

        x = np.array([[1.0], [3.0], [7.0], [9.0], [4.0], [10.0]])
        condition_index = np.array([0, 0, 1, 1, 2, 3])
        cell_batch = np.array(["a", "a", "b", "b", "a", "b"], dtype=object)
        means = np.vstack([x[condition_index == i].mean(axis=0) for i in range(4)])
        extended, n_cells, rows = batch_control_rows(x, condition_index, cell_batch, [0, 1], means)
        assert extended is means and rows == {"a": [0], "b": [1]}
        condition_batch = np.array(["a", "b", "a", "b"], dtype=object)
        with_rows, _ = control_relative_rows(extended, [0, 1], condition_batch, rows)
        default, _ = control_relative_rows(means, [0, 1], condition_batch)
        np.testing.assert_array_equal(with_rows, default)

    def test_batch_without_control_cells_uses_all_controls(self):
        from ping.fit import batch_control_rows

        x, condition_index, cell_batch, means = self._data()
        cell_batch = cell_batch.copy()
        cell_batch[6:] = "c"
        extended, _, rows = batch_control_rows(x, condition_index, cell_batch, [0], means)
        relative, _ = control_relative_rows(extended, [0], np.array(["a", "a", "c"], dtype=object), rows)
        np.testing.assert_allclose(relative[2], [20.0 - 6.0])
