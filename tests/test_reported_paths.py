"""Unit tests for code on the path of reported results.

Synthetic data only (fixed seeds, no data files, no network): the precision estimate the pair model
is fit in, the kernel-ridge pieces behind unseen-perturbation prediction, the bootstrap / permutation
summaries every table reports, the zero-shot pair predictions, the shared ground-truth override,
normalization, the program-basis overwrite guard, and the gene-to-program projection of baselines.
"""

from __future__ import annotations

import importlib.util
import itertools
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from ping.fit import cell_residual_precision, estimate_precision, refuse_to_overwrite_program_output
from ping.fit.programs import normalize_matrix
from ping.metrics import cosine, global_r2, relative_residual_norm
from ping.predict import (
    apply_canonical_observed,
    descriptor_kernel,
    fit_entity_kernel_ridge_extrapolation,
    kernel_ridge_single_lodo_gcv_full,
    moment_scale,
    naive_pair_prediction,
)
from ping.predict.reporting import bootstrap_metric_ci, permutation_pvalue

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# ping.fit.cell_residual_precision
# ---------------------------------------------------------------------------

class TestCellResidualPrecision:
    @staticmethod
    def _cells(seed=0, n_per_condition=(40, 55, 35, 50), n_features=5):
        rng = np.random.default_rng(seed)
        mixing = rng.normal(size=(n_features, n_features)) / np.sqrt(n_features) + np.eye(n_features)
        labels = np.repeat([f"cond_{k}" for k in (3, 0, 2, 1)], n_per_condition)  # not sorted
        order = rng.permutation(len(labels))  # conditions interleaved, as in a real obs table
        labels = labels[order]
        samples = rng.normal(size=(len(labels), n_features)) @ mixing
        for k, label in enumerate(np.unique(labels)):
            samples[labels == label] += 3.0 * (k + 1) * rng.normal(size=n_features)
        return samples, labels

    def test_equals_graphical_lasso_cv_on_within_condition_residuals(self):
        samples, labels = self._cells()
        residuals = np.empty_like(samples)
        for label in set(labels):
            rows = np.flatnonzero(labels == label)
            residuals[rows] = samples[rows] - samples[rows].sum(axis=0) / len(rows)
        _, expected, expected_details = estimate_precision(residuals, "graphical-lasso-cv", 1e-6, 5)

        precision, details = cell_residual_precision(samples, labels)

        assert precision == pytest.approx(expected, rel=1e-6, abs=1e-9)
        assert details["network_data"] == "cell-residuals"
        assert details["method"] == expected_details["method"] == "graphical-lasso-cv"
        assert details["n_samples"] == len(samples)

    def test_invariant_to_per_condition_mean_shift(self):
        samples, labels = self._cells(seed=1)
        rng = np.random.default_rng(11)
        shifted = samples.copy()
        for label in np.unique(labels):
            shifted[labels == label] += 50.0 * rng.normal(size=samples.shape[1])

        base, _ = cell_residual_precision(samples, labels)
        moved, _ = cell_residual_precision(shifted, labels)

        assert moved == pytest.approx(base, rel=1e-6, abs=1e-8)

    def test_symmetric_positive_definite(self):
        samples, labels = self._cells(seed=2)
        precision, _ = cell_residual_precision(samples, labels)
        assert precision.shape == (samples.shape[1], samples.shape[1])
        assert precision == pytest.approx(precision.T, abs=1e-10)
        assert np.linalg.eigvalsh(0.5 * (precision + precision.T)).min() > 0


# ---------------------------------------------------------------------------
# ping.predict.fit_entity_kernel_ridge_extrapolation
# ---------------------------------------------------------------------------

class TestEntityKernelRidgeExtrapolation:
    @staticmethod
    def _problem():
        # A, B, C are known; D has exactly A's features; E shares no feature with any known entity.
        features = np.array([
            [1.0, 0.2, 0.0, 0.0],   # A
            [0.2, 1.0, 0.1, 0.0],   # B
            [0.0, 0.1, 1.0, 0.0],   # C
            [1.0, 0.2, 0.0, 0.0],   # D == A
            [0.0, 0.0, 0.0, 1.0],   # E, orthogonal to A, B, C
        ])
        names = ["A", "B", "C", "D", "E"]
        kernel = features @ features.T
        rng = np.random.default_rng(0)
        known = {name: rng.normal(size=6) for name in ("A", "B", "C")}
        return names, kernel, known

    def test_returns_an_effect_for_every_entity(self):
        names, kernel, known = self._problem()
        out = fit_entity_kernel_ridge_extrapolation(names, kernel, known, np.array([1e-3, 1e-1, 1.0]))
        assert list(out) == names
        assert all(out[name].shape == (6,) for name in names)

    def test_unseen_entity_identical_to_a_training_entity_gets_its_effect_at_small_penalty(self):
        names, kernel, known = self._problem()
        out = fit_entity_kernel_ridge_extrapolation(names, kernel, known, np.array([1e-10]))
        assert out["D"] == pytest.approx(known["A"], rel=1e-6, abs=1e-6)
        # Known entities are returned as fitted values, which interpolate at a vanishing penalty.
        for name in known:
            assert out[name] == pytest.approx(known[name], rel=1e-6, abs=1e-6)

    def test_identical_kernel_rows_give_identical_predictions_at_any_penalty(self):
        names, kernel, known = self._problem()
        out = fit_entity_kernel_ridge_extrapolation(names, kernel, known, np.array([1e-2, 1.0, 100.0]))
        assert np.array_equal(out["D"], out["A"])

    def test_entity_with_zero_similarity_to_all_training_entities_gets_zero(self):
        names, kernel, known = self._problem()
        out = fit_entity_kernel_ridge_extrapolation(names, kernel, known, np.array([1e-3, 1e-1, 1.0]))
        assert np.array_equal(out["E"], np.zeros(6))


# ---------------------------------------------------------------------------
# ping.predict.kernel_ridge_single_lodo_gcv_full
# ---------------------------------------------------------------------------

class TestKernelRidgeAnalyticLeaveOneOut:
    def test_matches_brute_force_refits_with_returned_penalties(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(18, 25))
        y = x[:, :4] @ rng.normal(size=(4, 3)) + 0.3 * rng.normal(size=(18, 3))
        alphas = np.array([1e-2, 1e-1, 1.0, 10.0])

        details: dict = {}
        predicted, best_alphas = kernel_ridge_single_lodo_gcv_full(x, y, "linear", alphas, "none", details)

        assert predicted.shape == y.shape
        assert best_alphas.shape == (3,)
        assert set(best_alphas) <= set(alphas)
        assert details["response_center_chosen"] == "none"

        kernel = descriptor_kernel(x, x, "linear")
        brute = np.empty_like(y)
        for target, alpha in enumerate(best_alphas):
            for i in range(len(y)):
                keep = np.delete(np.arange(len(y)), i)
                dual = np.linalg.solve(kernel[np.ix_(keep, keep)] + alpha * np.eye(len(keep)), y[keep, target])
                brute[i, target] = kernel[i, keep] @ dual
        assert predicted == pytest.approx(brute, rel=1e-8, abs=1e-10)


# ---------------------------------------------------------------------------
# ping.predict.reporting.bootstrap_metric_ci / permutation_pvalue
# ---------------------------------------------------------------------------

def _well_behaved_predictions(seed=0, n=40, p=12, noise=0.4):
    rng = np.random.default_rng(seed)
    observed = rng.normal(size=(n, p))
    predicted = observed + noise * rng.normal(size=(n, p))
    return observed, predicted


class TestBootstrapMetricCI:
    def test_deterministic_given_seed(self):
        observed, predicted = _well_behaved_predictions()
        first = bootstrap_metric_ci(observed, predicted, n_bootstrap=200, rng=np.random.default_rng(5))
        second = bootstrap_metric_ci(observed, predicted, n_bootstrap=200, rng=np.random.default_rng(5))
        other = bootstrap_metric_ci(observed, predicted, n_bootstrap=200, rng=np.random.default_rng(6))
        assert first == second
        assert first != other
        assert first["bootstrap_n"] == 200 and first["bootstrap_ci"] == 0.95

    def test_interval_brackets_point_estimate(self):
        observed, predicted = _well_behaved_predictions()
        ci = bootstrap_metric_ci(observed, predicted, n_bootstrap=500, rng=np.random.default_rng(0))
        point = {
            "global_r2": global_r2(observed, predicted),
            "mean_cosine": float(np.mean([cosine(o, q) for o, q in zip(observed, predicted)])),
            "mean_relative_residual_norm": float(
                np.mean([relative_residual_norm(o, q) for o, q in zip(observed, predicted)])
            ),
        }
        for name, value in point.items():
            assert ci[f"{name}_ci_lower"] < value < ci[f"{name}_ci_upper"]

    def test_matches_per_iteration_resampling(self):
        observed, predicted = _well_behaved_predictions(seed=1, n=15, p=6)
        n_bootstrap = 150
        ci = bootstrap_metric_ci(observed, predicted, n_bootstrap=n_bootstrap, ci=0.9, rng=np.random.default_rng(7))

        rng = np.random.default_rng(7)
        r2s, cosines, rrns = [], [], []
        for _ in range(n_bootstrap):
            idx = rng.integers(0, len(observed), size=len(observed))
            r2s.append(global_r2(observed[idx], predicted[idx]))
            cosines.append(np.mean([cosine(observed[i], predicted[i]) for i in idx]))
            rrns.append(np.mean([relative_residual_norm(observed[i], predicted[i]) for i in idx]))
        for name, values in [("global_r2", r2s), ("mean_cosine", cosines), ("mean_relative_residual_norm", rrns)]:
            assert ci[f"{name}_ci_lower"] == pytest.approx(np.percentile(values, 5.0), rel=1e-9, abs=1e-12)
            assert ci[f"{name}_ci_upper"] == pytest.approx(np.percentile(values, 95.0), rel=1e-9, abs=1e-12)


class TestPermutationPvalue:
    def test_deterministic_given_seed(self):
        observed, predicted = _well_behaved_predictions(n=10)
        rng = np.random.default_rng(2)
        shuffled = predicted[rng.permutation(len(predicted))]
        first = permutation_pvalue(observed, shuffled, n_permutations=300, rng=np.random.default_rng(1))
        second = permutation_pvalue(observed, shuffled, n_permutations=300, rng=np.random.default_rng(1))
        assert first == second
        assert first["n_permutations"] == 300

    def test_perfect_pairing_gives_exactly_zero_without_plus_one(self):
        # 12 distinct rows: the identity is one permutation in 12!, so no null draw reaches the observed
        # statistic and the p-value is the plain proportion 0 / n_permutations (not 1 / (n_permutations + 1)).
        observed, _ = _well_behaved_predictions(n=12)
        out = permutation_pvalue(observed, observed.copy(), n_permutations=500, rng=np.random.default_rng(0))
        assert out["permutation_pvalue_global_r2"] == 0.0
        assert out["permutation_pvalue_mean_cosine"] == 0.0

    def test_equals_proportion_of_null_at_least_observed(self):
        observed, predicted = _well_behaved_predictions(seed=4, n=9, p=5, noise=3.0)
        n_permutations = 400
        out = permutation_pvalue(observed, predicted, n_permutations=n_permutations, rng=np.random.default_rng(3))

        rng = np.random.default_rng(3)
        real_r2 = global_r2(observed, predicted)
        real_cos = np.mean([cosine(o, q) for o, q in zip(observed, predicted)])
        null_r2, null_cos = [], []
        for _ in range(n_permutations):
            perm = rng.permutation(len(observed))
            null_r2.append(global_r2(observed, predicted[perm]))
            null_cos.append(np.mean([cosine(o, q) for o, q in zip(observed, predicted[perm])]))
        # Compare with a tolerance band so a null draw within rounding of the observed statistic cannot flip the test.
        for key, null, real in [("permutation_pvalue_global_r2", np.array(null_r2), real_r2),
                                ("permutation_pvalue_mean_cosine", np.array(null_cos), real_cos)]:
            lower = np.mean(null >= real + 1e-9)
            upper = np.mean(null >= real - 1e-9)
            assert lower <= out[key] <= upper
            assert 0.0 < out[key] < 1.0  # noisy predictions: neither extreme

    def test_shuffled_predictions_are_not_significant(self):
        observed, predicted = _well_behaved_predictions(n=30, noise=0.1)
        matched = permutation_pvalue(observed, predicted, n_permutations=500, rng=np.random.default_rng(0))
        shuffled = predicted[np.random.default_rng(9).permutation(len(predicted))]
        null = permutation_pvalue(observed, shuffled, n_permutations=500, rng=np.random.default_rng(0))
        assert matched["permutation_pvalue_mean_cosine"] == 0.0
        assert matched["permutation_pvalue_global_r2"] == 0.0
        assert null["permutation_pvalue_mean_cosine"] > 0.05
        assert null["permutation_pvalue_global_r2"] > 0.05


# ---------------------------------------------------------------------------
# ping.predict.moment_scale / naive_pair_prediction
# ---------------------------------------------------------------------------

class TestMomentScaleAndNaivePairs:
    OMEGA = np.array([[2.0, 0.5], [0.5, 1.0]])
    EFFECTS = pd.DataFrame([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], index=["a", "b", "c"], columns=["P0", "P1"])
    PAIRS = pd.DataFrame({
        "pair_id": ["a+b", "a+c", "b+zzz"],
        "entity_a": ["a", "a", "b"],
        "entity_b": ["b", "c", "zzz"],  # zzz has no single effect
    })

    def _expected_scale(self):
        def norm2(v):
            return float(v @ self.OMEGA @ v)

        d = self.EFFECTS.to_numpy()
        # ||a||^2 = 2, ||b||^2 = 1, ||c||^2 = 4; ||a+b||^2 = 4, ||a+c||^2 = 11, ||b+c||^2 = 8
        assert [norm2(v) for v in d] == [2.0, 1.0, 4.0]
        pair_norms = [norm2(d[i] + d[j]) for i, j in itertools.combinations(range(3), 2)]
        assert pair_norms == [4.0, 11.0, 8.0]
        return np.sqrt(2.0 * (7.0 / 3.0) / (23.0 / 3.0))

    def test_moment_scale_hand_example(self):
        scale, details = moment_scale(self.EFFECTS, self.OMEGA)
        assert scale == pytest.approx(self._expected_scale())
        assert scale**2 == pytest.approx(14.0 / 23.0)
        assert details["moment_scale"] == scale
        assert details["single_effect_mean_norm2"] == pytest.approx(7.0 / 3.0)
        assert details["empirical_single_sum_mean_norm2"] == pytest.approx(23.0 / 3.0)

    def test_moment_scale_rejects_misshapen_precision(self):
        with pytest.raises(ValueError):
            moment_scale(self.EFFECTS, np.eye(3))

    def test_naive_pair_prediction_scaled(self):
        predicted, details = naive_pair_prediction(self.EFFECTS, self.PAIRS, self.OMEGA)
        scale = self._expected_scale()
        assert list(predicted.index) == ["a+b", "a+c"]  # the pair with an unknown entity is omitted
        assert list(predicted.columns) == ["P0", "P1"]
        assert predicted.loc["a+b"].to_numpy() == pytest.approx(scale * np.array([1.0, 1.0]))
        assert predicted.loc["a+c"].to_numpy() == pytest.approx(scale * np.array([2.0, 1.0]))
        assert details["applied"] is True
        assert details["moment_scale"] == pytest.approx(scale)

    def test_naive_pair_prediction_unscaled_is_plain_sum(self):
        predicted, details = naive_pair_prediction(self.EFFECTS, self.PAIRS, self.OMEGA, apply_moment_scale=False)
        assert np.array_equal(predicted.loc["a+b"].to_numpy(), np.array([1.0, 1.0]))
        assert np.array_equal(predicted.loc["a+c"].to_numpy(), np.array([2.0, 1.0]))
        assert details["applied"] is False
        assert details["moment_scale"] == pytest.approx(self._expected_scale())  # still reported, not applied


# ---------------------------------------------------------------------------
# ping.predict.reporting.apply_canonical_observed
# ---------------------------------------------------------------------------

class TestApplyCanonicalObserved:
    PROGRAMS = ["P0", "P1", "P2"]

    def _canonical(self, tmp_path):
        canon = pd.DataFrame(
            np.arange(12, dtype=float).reshape(4, 3), index=["c3", "c1", "extra", "c2"], columns=self.PROGRAMS
        )
        path = tmp_path / "canonical.csv"
        canon.to_csv(path)
        return path, canon

    def test_replaces_every_row_by_condition_id(self, tmp_path):
        path, canon = self._canonical(tmp_path)
        own = np.full((3, 3), -1.0)
        out = apply_canonical_observed(path, ["c1", "c2", "c3"], self.PROGRAMS, own)
        assert np.array_equal(out, canon.loc[["c1", "c2", "c3"]].to_numpy())
        assert np.all(own == -1.0)  # the caller's array is not modified

    def test_missing_condition_raises(self, tmp_path):
        path, _ = self._canonical(tmp_path)
        with pytest.raises(ValueError, match="missing 1 of this run's held-out conditions"):
            apply_canonical_observed(path, ["c1", "not_there"], self.PROGRAMS, np.zeros((2, 3)))

    def test_program_columns_must_match_in_order(self, tmp_path):
        path, _ = self._canonical(tmp_path)
        with pytest.raises(ValueError, match="program columns"):
            apply_canonical_observed(path, ["c1"], ["P1", "P0", "P2"], np.zeros((1, 3)))

    def test_without_a_path_warns_and_returns_own_observed(self):
        own = np.ones((2, 3))
        with pytest.warns(UserWarning, match="No canonical-observed path"):
            out = apply_canonical_observed(None, ["c1", "c2"], self.PROGRAMS, own)
        assert out is own


# ---------------------------------------------------------------------------
# ping.fit.programs.normalize_matrix / ping.fit.refuse_to_overwrite_program_output
# ---------------------------------------------------------------------------

class TestNormalizeMatrix:
    COUNTS = np.array([[1.0, 3.0, 0.0, 6.0], [0.0, 0.0, 0.0, 0.0], [5.0, 0.0, 5.0, 10.0]])

    def _expected_logcp10k(self):
        expected = np.zeros_like(self.COUNTS)
        for i, row in enumerate(self.COUNTS):
            if row.sum() > 0:
                expected[i] = np.log1p(row / row.sum() * 10000.0)
        return expected

    def test_logcp10k_dense(self):
        out = normalize_matrix(self.COUNTS, "logcp10k")
        assert out == pytest.approx(self._expected_logcp10k(), rel=1e-12)
        assert np.array_equal(out[1], np.zeros(4))  # a cell with no counts stays zero

    def test_logcp10k_sparse_matches_dense(self):
        out = normalize_matrix(sp.csr_matrix(self.COUNTS), "logcp10k")
        assert isinstance(out, np.ndarray)
        assert out == pytest.approx(self._expected_logcp10k(), rel=1e-12)

    def test_none_returns_dense_float_unchanged(self):
        out = normalize_matrix(sp.csr_matrix(self.COUNTS), "none")
        assert isinstance(out, np.ndarray) and out.dtype == float
        assert np.array_equal(out, self.COUNTS)

    @pytest.mark.parametrize("method", ["logcp10k", "pflog"])
    def test_negative_values_rejected(self, method):
        with pytest.raises(ValueError, match="nonnegative"):
            normalize_matrix(np.array([[1.0, -1.0]]), method)

    def test_unknown_method_raises(self):
        with pytest.raises(ValueError, match="unknown normalization"):
            normalize_matrix(self.COUNTS, "not-a-method")

    def test_pflog_is_scclr_normalize_with_auto_target(self, monkeypatch):
        # PFlog's formula (centred log1p with a data-estimated overdispersion) lives in the external scclr
        # package; normalize_matrix must hand it the raw matrix with target="auto" and return its dense result.
        calls = []

        class _Result:
            def __init__(self, matrix):
                self._matrix = matrix

            def to_dense(self):
                return np.asarray(self._matrix, dtype=float) + 100.0

        def fake_normalize(matrix, target):
            calls.append((matrix, target))
            return _Result(matrix)

        monkeypatch.setitem(sys.modules, "scclr", types.SimpleNamespace(normalize=fake_normalize))
        out = normalize_matrix(self.COUNTS, "pflog")
        assert len(calls) == 1 and calls[0][0] is self.COUNTS and calls[0][1] == "auto"
        assert np.array_equal(out, self.COUNTS + 100.0)

    def test_pflog_without_scclr_raises_import_error(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "scclr", None)  # makes `import scclr` raise ImportError
        with pytest.raises(ImportError, match="scclr"):
            normalize_matrix(self.COUNTS, "pflog")

    def test_pflog_real_package_is_centred_and_finite(self):
        pytest.importorskip("scclr")
        rng = np.random.default_rng(0)
        counts = rng.poisson(3.0, size=(60, 25)).astype(float)
        out = normalize_matrix(counts, "pflog")
        assert out.shape == counts.shape
        assert np.all(np.isfinite(out))


class TestRefuseToOverwriteProgramOutput:
    def test_raises_when_file_exists(self, tmp_path):
        path = tmp_path / "gene_program_loadings.csv"
        path.write_text("existing basis\n")
        with pytest.raises(SystemExit, match="Refusing to overwrite"):
            refuse_to_overwrite_program_output(path, force=False)
        assert path.read_text() == "existing basis\n"

    def test_passes_with_force(self, tmp_path):
        path = tmp_path / "gene_program_loadings.csv"
        path.write_text("existing basis\n")
        assert refuse_to_overwrite_program_output(path, force=True) is None

    def test_passes_when_file_absent(self, tmp_path):
        assert refuse_to_overwrite_program_output(tmp_path / "absent.h5ad", force=False) is None


# ---------------------------------------------------------------------------
# ping.fit.project_response_to_programs
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def project_deltas():
    from ping.fit import project_response_to_programs

    return project_response_to_programs


class TestProjectDeltas:
    def test_matches_scaled_loading_projection(self, project_deltas):
        rng = np.random.default_rng(0)
        genes = [f"g{j}" for j in range(6)]
        loadings = pd.DataFrame(rng.uniform(0.0, 1.0, size=(3, 6)), index=["P0", "P1", "P2"], columns=genes)
        scale = pd.Series(rng.uniform(0.5, 2.0, size=6), index=genes[::-1])  # different order from the loadings
        deltas = pd.DataFrame(
            rng.normal(size=(2, 7)), index=["cond_a", "cond_b"], columns=["not_in_basis", *genes[::-1]]
        )

        projected = project_deltas(deltas, loadings, scale)

        assert list(projected.index) == ["cond_a", "cond_b"]
        assert list(projected.columns) == ["P0", "P1", "P2"]
        for cond in deltas.index:
            for program in loadings.index:
                numerator = sum(loadings.loc[program, g] * deltas.loc[cond, g] / scale[g] for g in genes)
                denominator = sum(loadings.loc[program, g] ** 2 for g in genes)
                assert projected.loc[cond, program] == pytest.approx(numerator / denominator, rel=1e-12)

    def test_raises_when_more_than_one_percent_of_loading_genes_missing(self, project_deltas):
        genes = [f"g{j}" for j in range(100)]
        loadings = pd.DataFrame(np.ones((2, 100)), index=["P0", "P1"], columns=genes)
        scale = pd.Series(np.ones(100), index=genes)
        deltas = pd.DataFrame(np.ones((1, 98)), index=["cond"], columns=genes[:98])  # 2% missing
        with pytest.raises(ValueError, match="missing 2 genes"):
            project_deltas(deltas, loadings, scale)

    def test_zero_fills_when_at_most_one_percent_missing(self, project_deltas):
        genes = [f"g{j}" for j in range(100)]
        loadings = pd.DataFrame(np.ones((2, 100)), index=["P0", "P1"], columns=genes)
        scale = pd.Series(np.full(100, 2.0), index=genes)
        deltas = pd.DataFrame(np.ones((1, 99)), index=["cond"], columns=genes[:99])  # exactly 1% missing
        projected = project_deltas(deltas, loadings, scale)
        # 99 present genes contribute 1 * (1 / 2); the missing one contributes 0; sum_g W^2 = 100.
        assert projected.to_numpy() == pytest.approx(np.full((1, 2), 99 * 0.5 / 100.0))
        assert list(deltas.columns) == genes[:99]  # the caller's frame is not modified


class TestMatchedReferenceFactor:
    """Sampling-variance factor of the matched-control reference (expected and drawn)."""

    @staticmethod
    def _panel(seed=0):
        import anndata as ad
        from ping.predict import build_control_lookup

        rng = np.random.default_rng(seed)
        # condition "drug": 30 cells in (b1, T), 10 in (b2, T); controls: 8 in (b1, T), 5 in (b2, T)
        batch = ["b1"] * 30 + ["b2"] * 10 + ["b1"] * 8 + ["b2"] * 5
        cond = ["drug"] * 40 + ["ctrl"] * 13
        obs = pd.DataFrame({"condition": cond, "batch": batch, "cell_type": "T"},
                           index=[f"c{i}" for i in range(53)])
        adata = ad.AnnData(X=rng.normal(size=(53, 3)), obs=obs)
        control_indices = np.arange(40, 53)
        lookup = build_control_lookup(obs, control_indices, "batch", "cell_type")
        return adata, np.arange(40), control_indices, lookup

    def test_formulas(self):
        from ping.predict import matched_reference_factor

        adata, target, control, lookup = self._panel()
        expected = matched_reference_factor(adata.obs, target, control, "batch", "cell_type", lookup)
        drawn = matched_reference_factor(adata.obs, target, control, "batch", "cell_type", lookup, drawn=True)
        want_expected = (30 / 40) ** 2 / 8 + (10 / 40) ** 2 / 5
        want_drawn = ((30 / 40) ** 2 * (1 / 30 + 1 / 8 - 1 / (30 * 8))
                      + (10 / 40) ** 2 * (1 / 10 + 1 / 5 - 1 / (10 * 5)))
        assert expected == pytest.approx(want_expected, rel=1e-12)
        assert drawn == pytest.approx(want_drawn, rel=1e-12)
        assert drawn > expected

    def test_expected_factor_matches_expected_matched_response(self):
        from ping.predict import expected_matched_response, matched_reference_factor

        adata, target, control, lookup = self._panel()
        _, _, factor = expected_matched_response(adata, "drug", control, "condition", "batch", "cell_type",
                                                 control_lookup=lookup, return_reference_factor=True)
        assert matched_reference_factor(adata.obs, target, control, "batch", "cell_type", lookup) == pytest.approx(factor)

    def test_drawn_factor_is_the_variance_of_the_drawn_reference(self):
        """Monte Carlo over control values and draws: Var(reference mean) = sigma^2 * factor (sigma = 1)."""
        from ping.predict import matched_control_indices, matched_reference_factor

        adata, target, control, lookup = self._panel()
        factor = matched_reference_factor(adata.obs, target, control, "batch", "cell_type", lookup, drawn=True)
        rng = np.random.default_rng(1)
        refs = []
        for _ in range(20000):
            values = rng.normal(size=adata.n_obs)
            idx = matched_control_indices(adata.obs, target, control, "batch", "cell_type", rng, control_lookup=lookup)
            refs.append(values[idx].mean())
        assert np.var(refs) == pytest.approx(factor, rel=0.05)

    def test_eb_combines_condition_factors_per_drug(self):
        from ping.predict import compute_eb_drug_effects

        pooled_var = np.array([1.0, 2.0])
        rows = [
            {"drug": "A", "response": np.array([1.0, 0.0]), "n": 30.0, "reference_factor": 0.02},
            {"drug": "A", "response": np.array([3.0, 0.0]), "n": 10.0, "reference_factor": 0.08},
            {"drug": "B", "response": np.array([-2.0, 1.0]), "n": 20.0, "reference_factor": 0.05},
            {"drug": "C", "response": np.array([0.5, -1.0]), "n": 20.0, "reference_factor": 0.05},
        ]
        eb, _, _ = compute_eb_drug_effects(rows, ["A", "B", "C"], pooled_var, ctrl_n=1e9)
        raw = np.array([[1.5, 0.0], [-2.0, 1.0], [0.5, -1.0]])
        factor = np.array([(30 / 40) ** 2 * 0.02 + (10 / 40) ** 2 * 0.08, 0.05, 0.05])
        samp = pooled_var[None, :] * (1 / np.array([40.0, 20.0, 20.0]) + factor)[:, None]
        tau2 = np.maximum(raw.var(axis=0, ddof=1) - samp.mean(axis=0), 0.0)
        want = raw * tau2 / (tau2 + samp)
        np.testing.assert_allclose(np.vstack([eb[d] for d in "ABC"]), want, rtol=1e-12)


# ---------------------------------------------------------------------------
# ping.predict.expected_matched_responses
# ---------------------------------------------------------------------------

def test_expected_matched_responses_matches_per_condition_calls():
    import anndata as ad

    from ping.predict import expected_matched_response, expected_matched_responses

    rng = np.random.default_rng(3)
    n = 400
    obs = pd.DataFrame({
        "condition": rng.choice(["ctrl", "A+ctrl", "B+ctrl", "A+B"], size=n, p=[0.4, 0.2, 0.2, 0.2]),
        "gemgroup": rng.integers(1, 4, size=n),
        "cell_type": "K562",
    }, index=[f"c{i}" for i in range(n)])
    adata = ad.AnnData(X=rng.normal(size=(n, 5)).astype(np.float32), obs=obs)
    control = np.flatnonzero(obs["condition"].to_numpy() == "ctrl")
    conditions = ["A+B", "A+ctrl", "B+ctrl", "absent"]
    responses, n_cells, factors = expected_matched_responses(
        adata, conditions, control, "condition", "gemgroup", "cell_type")
    for i, condition in enumerate(conditions[:3]):
        r, idx, f = expected_matched_response(adata, condition, control, "condition", "gemgroup", "cell_type",
                                              return_reference_factor=True)
        np.testing.assert_array_equal(responses[i], r)
        assert n_cells[i] == len(idx) and factors[i] == f
        # one cell type: the condition mean minus the cell-weighted mean of its batches' control means
        cells = np.flatnonzero(obs["condition"].to_numpy() == condition)
        lanes = obs["gemgroup"].to_numpy()
        reference = np.mean([adata.X[control[lanes[control] == lanes[c]]].mean(axis=0) for c in cells], axis=0)
        np.testing.assert_allclose(r, adata.X[cells].mean(axis=0) - reference, atol=1e-5)
    assert n_cells[3] == 0
