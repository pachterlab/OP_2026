"""Tests for metric utility functions in ping.predict."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ping.predict import (
    cosine,
    evaluate_joint_interaction,
    fit_joint_interaction,
    fit_single_drug_sigmoid,
    global_r2,
    log_dose,
    relative_residual_norm,
    run_dosage_interaction,
    sigmoid,
    vector_r2,
)
from ping.predict.modes.dosage_interaction import load_sparse_sweep_checkpoint


# ---------------------------------------------------------------------------
# cosine
# ---------------------------------------------------------------------------

class TestCosine:
    def test_identical_vectors(self):
        x = np.array([1.0, 2.0, 3.0])
        assert cosine(x, x) == pytest.approx(1.0)

    def test_opposite_vectors(self):
        x = np.array([1.0, 0.0, 0.0])
        assert cosine(x, -x) == pytest.approx(-1.0)

    def test_orthogonal_vectors(self):
        x = np.array([1.0, 0.0])
        y = np.array([0.0, 1.0])
        assert cosine(x, y) == pytest.approx(0.0)

    def test_zero_vector_returns_nan(self):
        x = np.array([0.0, 0.0])
        y = np.array([1.0, 2.0])
        assert math.isnan(cosine(x, y))
        assert math.isnan(cosine(y, x))

    def test_scale_invariant(self):
        x = np.array([1.0, 2.0, -1.0])
        y = np.array([3.0, -1.0, 0.5])
        assert cosine(x, y) == pytest.approx(cosine(10.0 * x, 0.5 * y))


# ---------------------------------------------------------------------------
# relative_residual_norm
# ---------------------------------------------------------------------------

class TestRelativeResidualNorm:
    def test_perfect_prediction_is_zero(self):
        x = np.array([1.0, 2.0, 3.0])
        assert relative_residual_norm(x, x) == pytest.approx(0.0)

    def test_zero_prediction_is_one(self):
        # ||x - 0|| / ||x|| = 1
        x = np.array([3.0, 4.0])
        assert relative_residual_norm(x, np.zeros(2)) == pytest.approx(1.0)

    def test_known_value(self):
        observed = np.array([3.0, 4.0])  # norm = 5
        predicted = np.array([0.0, 4.0])  # residual = [3, 0], norm = 3
        assert relative_residual_norm(observed, predicted) == pytest.approx(3.0 / 5.0)

    def test_zero_observed_returns_nan(self):
        assert math.isnan(relative_residual_norm(np.zeros(3), np.array([1.0, 0.0, 0.0])))


# ---------------------------------------------------------------------------
# vector_r2
# ---------------------------------------------------------------------------

class TestVectorR2:
    def test_perfect_prediction_is_one(self):
        y = np.array([1.0, 2.0, 3.0, 4.0])
        assert vector_r2(y, y) == pytest.approx(1.0)

    def test_mean_prediction_is_zero(self):
        y = np.array([1.0, 2.0, 3.0, 4.0])
        mean_pred = np.full_like(y, y.mean())
        assert vector_r2(y, mean_pred) == pytest.approx(0.0, abs=1e-12)

    def test_worse_than_mean_is_negative(self):
        y = np.array([1.0, 2.0, 3.0, 4.0])
        bad_pred = -y  # very wrong
        assert vector_r2(y, bad_pred) < 0.0

    def test_constant_observed_returns_nan(self):
        y = np.array([2.0, 2.0, 2.0])
        assert math.isnan(vector_r2(y, y))


# ---------------------------------------------------------------------------
# global_r2
# ---------------------------------------------------------------------------

class TestGlobalR2:
    def test_perfect_prediction_is_one(self):
        observed = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        assert global_r2(observed, observed) == pytest.approx(1.0)

    def test_column_mean_prediction_is_zero(self):
        observed = np.array([[1.0, 10.0], [3.0, 20.0], [5.0, 30.0]])
        predicted = np.tile(observed.mean(axis=0), (3, 1))
        assert global_r2(observed, predicted) == pytest.approx(0.0, abs=1e-12)

    def test_worse_than_mean_is_negative(self):
        observed = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        assert global_r2(observed, -observed) < 0.0

    def test_all_constant_observed_returns_nan(self):
        observed = np.ones((4, 3)) * 2.0
        assert math.isnan(global_r2(observed, observed))


# ---------------------------------------------------------------------------
# dosage_curves
# ---------------------------------------------------------------------------

class TestFitSingleDrugSigmoid:
    def test_recovers_known_parameters_noiseless(self):
        doses = np.array([0, 0.1, 1, 10, 100, 1000], dtype=float)
        true_beta = np.array([2.0, -1.5])
        true_kappa = np.array([1.2, 0.8])
        true_cstar = np.array([1.0, -0.5])
        c = log_dose(doses)
        responses = np.stack(
            [sigmoid(c, true_beta[p], true_kappa[p], true_cstar[p]) for p in range(2)],
            axis=1,
        )
        params = fit_single_drug_sigmoid(doses, responses)
        assert params[:, 0] == pytest.approx(true_beta, abs=1e-6)
        assert params[:, 1] == pytest.approx(true_kappa, abs=1e-6)
        assert params[:, 2] == pytest.approx(true_cstar, abs=1e-6)

    def test_falls_back_to_flat_curve_on_convergence_failure(self):
        # A single dose point can't identify a 3-parameter sigmoid; the fit
        # must fall back to a well-defined (beta=0) curve rather than raise.
        doses = np.array([10.0])
        responses = np.array([[5.0]])
        params = fit_single_drug_sigmoid(doses, responses)
        assert params.shape == (1, 3)
        assert np.all(np.isfinite(params))


class TestFitJointInteraction:
    _DOSES = np.array([0, 1, 10, 100, 1000], dtype=float)

    def _grid_doses(self):
        d1, d2 = np.meshgrid(self._DOSES, self._DOSES)
        return d1.ravel(), d2.ravel()

    @pytest.mark.parametrize("variant", ["beta_scaled", "unscaled"])
    def test_recovers_known_parameters_noiseless(self, variant):
        dose1, dose2 = self._grid_doses()
        true_params = np.array([[0.3, 2.0, 1.2, 1.0, -1.5, 0.8, -0.5, 1.1]])
        y = evaluate_joint_interaction(dose1, dose2, true_params, variant=variant)
        fitted = fit_joint_interaction(dose1, dose2, y, variant=variant)
        assert fitted[0] == pytest.approx(true_params[0], abs=1e-5)

    @pytest.mark.parametrize("variant", ["beta_scaled", "unscaled"])
    def test_falls_back_to_finite_guess_on_convergence_failure(self, variant):
        # A single training point can't identify 8 free parameters; the fit
        # must fall back to a well-defined guess rather than raise.
        dose1 = np.array([10.0])
        dose2 = np.array([10.0])
        responses = np.array([[5.0]])
        params = fit_joint_interaction(dose1, dose2, responses, variant=variant)
        assert params.shape == (1, 8)
        assert np.all(np.isfinite(params))

    def test_invalid_variant_raises(self):
        dose1, dose2 = self._grid_doses()
        y = np.ones((dose1.shape[0], 1))
        with pytest.raises(ValueError, match="variant"):
            fit_joint_interaction(dose1, dose2, y, variant="bogus")
        params = np.zeros((1, 8))
        with pytest.raises(ValueError, match="variant"):
            evaluate_joint_interaction(dose1, dose2, params, variant="bogus")

    def test_init_params_seed_without_constraining_fit(self):
        # A deliberately poor init (far from the true values) should still
        # converge to the true parameters given enough data -- init_params
        # only seeds curve_fit, it doesn't clamp the result.
        dose1, dose2 = self._grid_doses()
        true_params = np.array([[0.0, 1.5, 1.0, 0.0, 1.5, 1.0, 0.0, 0.5]])
        y = evaluate_joint_interaction(dose1, dose2, true_params, variant="unscaled")
        bad_init1 = np.array([[0.2, 3.0, 2.0]])
        bad_init2 = np.array([[0.2, 3.0, -2.0]])
        fitted = fit_joint_interaction(
            dose1, dose2, y, variant="unscaled", init_params1=bad_init1, init_params2=bad_init2
        )
        assert fitted[0] == pytest.approx(true_params[0], abs=1e-4)


# ---------------------------------------------------------------------------
# run_dosage_interaction
# ---------------------------------------------------------------------------

def _write_dosage_interaction_fixture(tmp_path, seed=6, noise_sd=(0.03, 0.6, 0.03)):
    """Synthetic Dasatinib/Halcinonide-style dose grid with an injected D-SPIN
    structured response (sigmoid + interaction) plus a precision matrix in
    which the first two programs are positively correlated (sharing the same
    true interaction strength) and the third is uncoupled. Program 1's
    observation noise is deliberately much larger than program 0's.
    """
    rng = np.random.default_rng(seed)
    program_names = ["prog_shared_a", "prog_shared_b", "prog_solo"]
    n_programs = len(program_names)
    beta1 = np.array([2.0, 2.0, 1.5])
    beta2 = np.array([1.5, 1.5, 1.0])
    kappa1 = np.array([1.2, 1.2, 1.0])
    kappa2 = np.array([1.0, 1.0, 1.0])
    cstar1 = np.array([1.0, 1.0, 1.0])
    cstar2 = np.array([0.5, 0.5, 0.5])
    true_gamma = np.array([1.0, 1.0, -0.6])
    doses = [0, 1, 10, 100, 1000]

    def full_response(d1, d2):
        c1, c2 = log_dose(np.array([d1])), log_dose(np.array([d2]))
        out = np.zeros(n_programs)
        for p in range(n_programs):
            s1 = sigmoid(c1, beta1[p], kappa1[p], cstar1[p])[0]
            s2 = sigmoid(c2, beta2[p], kappa2[p], cstar2[p])[0]
            out[p] = s1 + s2 + true_gamma[p] * s1 * s2
        return out

    noise_sd = np.array(noise_sd)
    rows = {}
    for d1 in doses:
        for d2 in doses:
            condition_id = f"Dasatinib_{d1:g}_Halcinonide_{d2:g}_CD3"
            rows[condition_id] = full_response(d1, d2) + rng.normal(0, 1, n_programs) * noise_sd
    responses = pd.DataFrame.from_dict(rows, orient="index", columns=program_names)

    precision = np.eye(n_programs) * 0.1
    precision[0, 1] = precision[1, 0] = -4.0
    precision[0, 0] = precision[1, 1] = 4.1
    precision_df = pd.DataFrame(precision, index=program_names, columns=program_names)

    responses_path = tmp_path / "responses.csv"
    precision_path = tmp_path / "precision.csv"
    responses.to_csv(responses_path)
    precision_df.to_csv(precision_path)
    # Each row's measurement variance: the noise added above.
    pd.DataFrame(np.tile(noise_sd ** 2, (len(responses), 1)), index=responses.index, columns=program_names).to_csv(
        tmp_path / "responses_variance.csv")
    return responses_path, precision_path, program_names, true_gamma


def _dosage_interaction_args(
    tmp_path, responses_path, precision_path,
    sparse_training_sizes=None, sparse_training_repeats=5, sparse_training_seed=0,
):
    return argparse.Namespace(
        responses=str(responses_path),
        precision=str(precision_path),
        response_variance=str(Path(responses_path).with_name("responses_variance.csv")),
        output_dir=str(tmp_path / "out"),
        method_label="test",
        top_n=5,
        sparse_training_sizes=sparse_training_sizes,
        sparse_training_repeats=sparse_training_repeats,
        sparse_training_seed=sparse_training_seed,
        grid_specs=None,
    )


class TestRunDosageInteraction:
    def test_writes_expected_outputs_and_summary(self, tmp_path):
        responses_path, precision_path, program_names, _ = _write_dosage_interaction_fixture(tmp_path)
        summary = run_dosage_interaction(_dosage_interaction_args(tmp_path, responses_path, precision_path))

        for label in (
            "additive_baseline",
            "dspin_joint_fit_gamma",
            "dspin_joint_fit_gamma_unscaled",
            "pair_model",
            "pair_model_no_dose_kernel",
        ):
            assert label in summary
            assert math.isfinite(summary[label]["mean_cosine"])
            assert math.isfinite(summary[label]["global_r2"])

        out_dir = tmp_path / "out"
        for filename in (
            "observed_response.csv",
            "additive_baseline_predicted_response.csv",
            "dspin_joint_fit_gamma_predicted_response.csv",
            "dspin_joint_fit_gamma_unscaled_predicted_response.csv",
            "pair_model_predicted_response.csv",
            "pair_model_no_dose_kernel_predicted_response.csv",
            "prediction_conditions.csv",
            "prediction_metrics_by_condition.csv",
            "prediction_metrics_summary.csv",
            "joint_fit_gamma_by_program.csv",
            "pair_model_parameters.csv",
            "pair_model_corrections.csv",
            "pair_model_selected_hyperparameters.csv",
            "top_prediction_residual_programs.csv",
            "dosage_model_timing.csv",
            "summary.json",
        ):
            assert (out_dir / filename).exists(), f"missing output: {filename}"
        # the dose kernel's chosen length scale is one of the candidates, and PING beats the additive sum
        params = pd.read_csv(out_dir / "pair_model_parameters.csv")
        assert set(params["dose_length_scale"]) <= {2.0, 1.0, 0.5, 0.0}
        assert summary["pair_model"]["mean_relative_residual_norm"] < summary["additive_baseline"][
            "mean_relative_residual_norm"]

    def test_joint_fit_gamma_diagnostics_are_finite(self, tmp_path):
        # The fixture is generated from the beta-scaled model, so this just
        # checks the model runs end-to-end and produces sane values -- not
        # that it recovers the fixture's true gamma exactly.
        responses_path, precision_path, program_names, _ = _write_dosage_interaction_fixture(tmp_path)
        run_dosage_interaction(_dosage_interaction_args(tmp_path, responses_path, precision_path))

        joint_df = pd.read_csv(tmp_path / "out" / "joint_fit_gamma_by_program.csv")
        assert set(joint_df["program"]) == set(program_names)
        assert np.all(np.isfinite(joint_df["gamma_beta_scaled"]))
        assert np.all(np.isfinite(joint_df["gamma_unscaled"]))

    def test_model_timing_csv_has_one_row_per_headline_model_per_grid(self, tmp_path):
        responses_path, precision_path, program_names, _ = _write_dosage_interaction_fixture(tmp_path)
        run_dosage_interaction(_dosage_interaction_args(tmp_path, responses_path, precision_path))

        timing_df = pd.read_csv(tmp_path / "out" / "dosage_model_timing.csv")
        assert set(timing_df["model"]) == {
            "additive_baseline",
            "dspin_joint_fit",
            "pair_model",
        }
        # The fixture defines a single grid (Dasatinib/Halcinonide-style).
        assert len(timing_df) == 3
        for col in ("setup_time_seconds", "loco_time_seconds", "total_time_seconds"):
            assert np.all(timing_df[col] >= 0.0)
            assert np.all(np.isfinite(timing_df[col]))
        # total = setup + loco, exactly, for every row.
        assert timing_df["total_time_seconds"].to_numpy() == pytest.approx(
            (timing_df["setup_time_seconds"] + timing_df["loco_time_seconds"]).to_numpy()
        )
        # The joint fit does real nonlinear work per fold; its LOCO time
        # should be nonzero (the timer must wrap the fit itself, not read ~0).
        joint_row = timing_df[timing_df["model"] == "dspin_joint_fit"].iloc[0]
        assert joint_row["loco_time_seconds"] > 0.0

    def test_precision_missing_program_raises_clear_error(self, tmp_path):
        responses_path, precision_path, program_names, _ = _write_dosage_interaction_fixture(tmp_path)
        bad_precision = pd.read_csv(precision_path, index_col=0).drop(columns=["prog_solo"], index=["prog_solo"])
        bad_precision_path = tmp_path / "bad_precision.csv"
        bad_precision.to_csv(bad_precision_path)

        with pytest.raises(FloatingPointError):
            run_dosage_interaction(_dosage_interaction_args(tmp_path, responses_path, bad_precision_path))

    def test_sparse_training_sweep_file_written_only_when_requested(self, tmp_path):
        responses_path, precision_path, program_names, _ = _write_dosage_interaction_fixture(tmp_path)
        run_dosage_interaction(_dosage_interaction_args(tmp_path, responses_path, precision_path))
        assert not (tmp_path / "out" / "dosage_sparse_training_sweep.csv").exists()

    def test_sparse_training_sweep_writes_expected_shape(self, tmp_path):
        responses_path, precision_path, program_names, _ = _write_dosage_interaction_fixture(tmp_path)
        run_dosage_interaction(
            _dosage_interaction_args(
                tmp_path, responses_path, precision_path,
                sparse_training_sizes="0,1,3", sparse_training_repeats=4,
            )
        )
        sweep_path = tmp_path / "out" / "dosage_sparse_training_sweep.csv"
        assert sweep_path.exists()
        draws_path = tmp_path / "out" / "dosage_sparse_training_draws.csv"
        assert draws_path.exists()
        draws = pd.read_csv(draws_path)
        assert set(draws.columns) == {
            "grid", "model", "n_combo_train", "draw_label", "draw_index",
            "n_heldout", "mean_cosine", "global_r2", "mean_relative_residual_norm",
            "rrmse",
        }
        # No duplicate checkpoint rows for the same (grid, model, size, draw).
        key_cols = ["grid", "model", "n_combo_train", "draw_label", "draw_index"]
        assert not draws.duplicated(subset=key_cols).any()

        sweep = pd.read_csv(sweep_path)
        assert set(sweep["n_combo_train"]) == {0, 1, 3}
        assert set(sweep["model"]) == {
            "additive_baseline",
            "dspin_joint_fit_gamma",
            "pair_model",
        }
        assert np.all(np.isfinite(sweep["mean_cosine"]))
        assert np.all(np.isfinite(sweep["global_r2"]))
        assert np.all(np.isfinite(sweep["mean_relative_residual_norm"]))
        assert np.all(np.isfinite(sweep["rrmse"]))
        # Only size 1 gets the paper's specific "saturating dose" comparison point.
        size1 = sweep[sweep["n_combo_train"] == 1]
        assert size1["saturating_dose_mean_cosine"].notna().all()
        for size in (0, 3):
            rows = sweep[sweep["n_combo_train"] == size]
            assert rows["saturating_dose_mean_cosine"].isna().all()

    def test_sparse_training_zero_combos_joint_fit_reduces_to_sigmoid_sum(self, tmp_path):
        # Paper's own stated convention: "When none of the dosage combination
        # data is provided, the last term is ill-defined, and we set gamma =
        # 0" -- at size 0 the joint fit's prediction reduces to the sum of
        # the two single-drug sigmoids (no alpha, no interaction), which is
        # close to but not exactly the additive baseline (that uses the raw
        # observed marginal values, not the fitted sigmoid reconstruction of
        # them) -- so this only checks the joint-fit-at-n=0 row runs and
        # produces a finite, sane result, not exact equality with additive.
        responses_path, precision_path, program_names, _ = _write_dosage_interaction_fixture(tmp_path)
        run_dosage_interaction(
            _dosage_interaction_args(
                tmp_path, responses_path, precision_path,
                sparse_training_sizes="0", sparse_training_repeats=1,
            )
        )
        sweep = pd.read_csv(tmp_path / "out" / "dosage_sparse_training_sweep.csv")
        dspin_row = sweep[sweep["model"] == "dspin_joint_fit_gamma"].iloc[0]
        assert math.isfinite(dspin_row["mean_cosine"])
        assert math.isfinite(dspin_row["global_r2"])

    def test_sparse_training_zero_combos_pair_model_matches_additive_baseline_exactly(self, tmp_path):
        # Unlike the joint fit's n=0 fallback (sigmoid-sum reconstruction),
        # the pair model with no training pairs has c0 = 1 and no corrections,
        # i.e. exactly the additive sum of the raw single-dose responses.
        responses_path, precision_path, program_names, _ = _write_dosage_interaction_fixture(tmp_path)
        run_dosage_interaction(
            _dosage_interaction_args(
                tmp_path, responses_path, precision_path,
                sparse_training_sizes="0", sparse_training_repeats=1,
            )
        )
        sweep = pd.read_csv(tmp_path / "out" / "dosage_sparse_training_sweep.csv")
        additive_row = sweep[sweep["model"] == "additive_baseline"].iloc[0]
        pair_row = sweep[sweep["model"] == "pair_model"].iloc[0]
        assert pair_row["mean_cosine"] == pytest.approx(additive_row["mean_cosine"])
        assert pair_row["global_r2"] == pytest.approx(additive_row["global_r2"])

    def test_sparse_training_small_size_enumerates_exhaustively_not_randomly(self, tmp_path):
        # The fixture's grid has 16 combo points, so size=1 has only 16
        # distinct possible training sets -- far fewer than a requested
        # n_repeats=200 -- and should be enumerated exactly once each
        # (draw_label "exhaustive", n_repeats == 16) rather than drawn
        # 200 times with heavy duplication. size=3 (560 possible subsets,
        # comfortably above 200) should still be genuinely random.
        responses_path, precision_path, program_names, _ = _write_dosage_interaction_fixture(tmp_path)
        run_dosage_interaction(
            _dosage_interaction_args(
                tmp_path, responses_path, precision_path,
                sparse_training_sizes="1,3", sparse_training_repeats=200,
            )
        )
        draws = pd.read_csv(tmp_path / "out" / "dosage_sparse_training_draws.csv")
        size1 = draws[draws["n_combo_train"] == 1]
        size3 = draws[draws["n_combo_train"] == 3]
        # size=1 also has one "saturating" row per model (D-SPIN's specific
        # single-point choice, evaluated separately from the exhaustive sweep).
        assert set(size1["draw_label"]) == {"exhaustive", "saturating"}
        assert set(size3["draw_label"]) == {"random"}
        n_models = size1["model"].nunique()
        assert len(size1[size1["draw_label"] == "exhaustive"]) == 16 * n_models
        assert len(size1[size1["draw_label"] == "saturating"]) == n_models
        assert len(size3) == 200 * n_models

        sweep = pd.read_csv(tmp_path / "out" / "dosage_sparse_training_sweep.csv")
        assert set(sweep[sweep["n_combo_train"] == 1]["n_repeats"]) == {16}
        assert set(sweep[sweep["n_combo_train"] == 3]["n_repeats"]) == {200}

    def test_load_sparse_sweep_checkpoint_deletes_stale_schema_file(self, tmp_path):
        # A checkpoint without the mean_relative_residual_norm column
        # must not just be ignored in-memory -- it must be deleted, or a
        # resumed run's appends (no header written, since the file already
        # exists) land below a header with other columns and produce a file
        # with inconsistent column counts per row that a later read (e.g.
        # for the next grid in the same run) cannot parse at all.
        checkpoint_path = tmp_path / "stale_draws.csv"
        checkpoint_path.write_text(
            "grid,model,n_combo_train,draw_label,draw_index,n_heldout,mean_cosine,global_r2\n"
            "g,m,1,random,0,10,0.9,0.5\n"
        )
        result = load_sparse_sweep_checkpoint(checkpoint_path)
        assert result == {}
        assert not checkpoint_path.exists()

    def test_sparse_training_sweep_deterministic_given_seed(self, tmp_path):
        responses_path, precision_path, program_names, _ = _write_dosage_interaction_fixture(tmp_path)
        run_dosage_interaction(
            _dosage_interaction_args(
                tmp_path, responses_path, precision_path,
                sparse_training_sizes="1", sparse_training_repeats=3, sparse_training_seed=42,
            )
        )
        first = pd.read_csv(tmp_path / "out" / "dosage_sparse_training_sweep.csv")

        run_dosage_interaction(
            _dosage_interaction_args(
                tmp_path, responses_path, precision_path,
                sparse_training_sizes="1", sparse_training_repeats=3, sparse_training_seed=42,
            )
        )
        second = pd.read_csv(tmp_path / "out" / "dosage_sparse_training_sweep.csv")
        pd.testing.assert_frame_equal(first, second)

    def test_sparse_training_sweep_parallel_equals_serial(self, tmp_path):
        # D-SPIN's draws computed in worker processes are the same draws and fits as the serial sweep.
        responses_path, precision_path, program_names, _ = _write_dosage_interaction_fixture(tmp_path)
        outputs = {}
        for jobs in (1, 2):
            args = _dosage_interaction_args(
                tmp_path, responses_path, precision_path,
                sparse_training_sizes="0,1,3", sparse_training_repeats=3, sparse_training_seed=5,
            )
            args.output_dir = str(tmp_path / f"out_jobs{jobs}")
            args.sparse_training_jobs = jobs
            run_dosage_interaction(args)
            keys = ["grid", "model", "n_combo_train", "draw_label", "draw_index"]
            outputs[jobs] = (
                pd.read_csv(tmp_path / f"out_jobs{jobs}" / "dosage_sparse_training_sweep.csv"),
                pd.read_csv(tmp_path / f"out_jobs{jobs}" / "dosage_sparse_training_draws.csv")
                .sort_values(keys).reset_index(drop=True),
            )
        pd.testing.assert_frame_equal(outputs[1][0], outputs[2][0])
        pd.testing.assert_frame_equal(outputs[1][1], outputs[2][1])

    def test_sparse_training_sweep_resumes_from_checkpoint(self, tmp_path):
        # Proves resumption actually reuses cached draws (not just that two
        # from-scratch runs happen to agree): corrupt one checkpointed draw's
        # value between two runs and confirm the second run's aggregate
        # reflects the corrupted value rather than recomputing it fresh.
        responses_path, precision_path, program_names, _ = _write_dosage_interaction_fixture(tmp_path)
        run_dosage_interaction(
            _dosage_interaction_args(
                tmp_path, responses_path, precision_path,
                sparse_training_sizes="1", sparse_training_repeats=4, sparse_training_seed=7,
            )
        )
        draws_path = tmp_path / "out" / "dosage_sparse_training_draws.csv"
        draws = pd.read_csv(draws_path)
        target_mask = (
            (draws["model"] == "dspin_joint_fit_gamma")
            & (draws["n_combo_train"] == 1)
            & (draws["draw_label"] == "random")
            & (draws["draw_index"] == 0)
        )
        assert target_mask.sum() == 1
        draws.loc[target_mask, "mean_cosine"] = -999.0
        draws.to_csv(draws_path, index=False)

        run_dosage_interaction(
            _dosage_interaction_args(
                tmp_path, responses_path, precision_path,
                sparse_training_sizes="1", sparse_training_repeats=4, sparse_training_seed=7,
            )
        )
        sweep = pd.read_csv(tmp_path / "out" / "dosage_sparse_training_sweep.csv")
        row = sweep[(sweep["model"] == "dspin_joint_fit_gamma") & (sweep["n_combo_train"] == 1)].iloc[0]
        # The corrupted draw is one of 4 random draws averaged together; a
        # -999 outlier must drag the aggregate far below any real cosine
        # value (bounded in [-1, 1]) if -- and only if -- it was reused from
        # the checkpoint rather than recomputed from scratch.
        assert row["mean_cosine"] < -100

        # The checkpoint itself must not have grown a duplicate row for the
        # already-cached (corrupted) draw.
        draws_after = pd.read_csv(draws_path)
        key_cols = ["grid", "model", "n_combo_train", "draw_label", "draw_index"]
        assert not draws_after.duplicated(subset=key_cols).any()
        target_mask_after = (
            (draws_after["model"] == "dspin_joint_fit_gamma")
            & (draws_after["n_combo_train"] == 1)
            & (draws_after["draw_label"] == "random")
            & (draws_after["draw_index"] == 0)
        )
        assert target_mask_after.sum() == 1
        assert (draws_after.loc[target_mask_after, "mean_cosine"] == -999.0).all()


class TestComputeEbDrugEffectsPerDrugWeights:
    """Each drug's EB weight must use its own sampling variance,
    tau^2 / (tau^2 + sigma^2 (1/n_d + 1/n_ctrl))."""

    def test_weights_follow_each_drugs_cell_count(self):
        from ping.predict.conditions import compute_eb_drug_effects

        rng = np.random.default_rng(1)
        pooled_var = np.full(4, 2.0)
        drugs = ["A", "B", "C", "D"]
        raw = {d: rng.normal(scale=3.0, size=4) for d in drugs}
        n_cells = {"A": 50.0, "B": 400.0, "C": 200.0, "D": 200.0}
        rows = [{"drug": d, "response": raw[d], "n": n_cells[d]} for d in drugs]
        eb, _, details = compute_eb_drug_effects(rows, drugs, pooled_var, ctrl_n=1000.0)
        raw_mat = np.vstack([raw[d] for d in drugs])
        samp = pooled_var[None, :] * np.array([1 / n_cells[d] + 1 / 1000.0 for d in drugs])[:, None]
        tau2 = np.maximum(raw_mat.var(axis=0, ddof=1) - samp.mean(axis=0), 0.0)
        expected = tau2[None, :] / (tau2[None, :] + samp)
        got = np.vstack([eb[d] / raw[d] for d in drugs])
        np.testing.assert_allclose(got, expected, rtol=1e-10)
        # The 50-cell drug must be shrunk more than the 400-cell drug.
        assert np.all(got[0] < got[1])
        assert 0.0 < details["mean_shrinkage_weight"] <= 1.0


class TestResponseCenterCV:
    """With an identity kernel a left-out row is predicted by the centre alone, so the leave-one-out choice
    between the training mean and zero is known in closed form."""

    def test_picks_train_mean_for_shared_offset(self):
        from ping.predict import response_center_vector

        rng = np.random.default_rng(0)
        y = 5.0 + 0.1 * rng.standard_normal((8, 3))
        details: dict = {}
        center = response_center_vector(np.eye(8), y, np.array([1.0]), "cv", details)
        assert details["response_center_chosen"] == "train-mean"
        assert center == pytest.approx(y.mean(axis=0))
        assert details["loo_sse_train_mean"] < details["loo_sse_none"]

    def test_picks_zero_for_zero_mean_responses(self):
        from ping.predict import response_center_vector

        y = np.array([[1.0, -2.0], [-1.0, 2.0], [2.0, 1.0], [-2.0, -1.0]])
        details: dict = {}
        center = response_center_vector(np.eye(4), y, np.array([1.0]), "cv", details)
        assert details["response_center_chosen"] == "none"
        assert np.all(center == 0.0)

    def test_fixed_modes_unchanged(self):
        from ping.predict import response_center_vector

        y = np.arange(6.0).reshape(3, 2)
        assert response_center_vector(np.eye(3), y, np.array([1.0]), "train-mean") == pytest.approx(y.mean(axis=0))
        assert np.all(response_center_vector(np.eye(3), y, np.array([1.0]), "none") == 0.0)


class TestExpectedMatchedResponse:
    """expected_matched_response is the expectation of cell_matched_response over the matched-control draw."""

    @staticmethod
    def _adata():
        import anndata as ad

        rng = np.random.default_rng(0)
        obs = pd.DataFrame({
            "cond": ["ctrl"] * 8 + ["drugA"] * 5,
            "batch": ["b1", "b1", "b1", "b2", "b2", "b2", "b1", "b2"] + ["b1", "b1", "b2", "b2", "b3"],
            "ctype": ["T", "T", "M", "T", "M", "M", "M", "T"] + ["T", "M", "T", "T", "M"],
        })
        obs.index = [f"c{i}" for i in range(len(obs))]
        return ad.AnnData(X=rng.normal(size=(len(obs), 3)), obs=obs)

    def test_matches_hand_computed_expectation(self):
        from ping.predict import expected_matched_response

        a = self._adata()
        ctrl = np.arange(8)
        X, ob = a.X, a.obs
        stratum = lambda b, c: ctrl[(ob["batch"].iloc[:8] == b).to_numpy() & (ob["ctype"].iloc[:8] == c).to_numpy()]  # noqa: E731
        # cells of drugA: (b1,T), (b1,M), (b2,T), (b2,T), (b3,M) -> b3 has no controls: fall back to cell type M
        refs = [X[stratum("b1", "T")].mean(0), X[stratum("b1", "M")].mean(0), X[stratum("b2", "T")].mean(0),
                X[stratum("b2", "T")].mean(0), X[ctrl[(ob["ctype"].iloc[:8] == "M").to_numpy()]].mean(0)]
        expected = X[8:].mean(0) - np.mean(refs, axis=0)
        got, idx = expected_matched_response(a, "drugA", ctrl, "cond", "batch", "ctype")
        assert list(idx) == [8, 9, 10, 11, 12]
        assert got == pytest.approx(expected)

    def test_is_mean_of_random_matched_draws(self):
        from ping.predict import cell_matched_response, expected_matched_response

        a = self._adata()
        ctrl = np.arange(8)
        rng = np.random.default_rng(1)
        draws = np.mean([cell_matched_response(a, "drugA", ctrl, "cond", "batch", "ctype", rng)[0]
                         for _ in range(4000)], axis=0)
        got, _ = expected_matched_response(a, "drugA", ctrl, "cond", "batch", "ctype")
        assert got == pytest.approx(draws, abs=0.03)


class TestPairModel:
    """ping.predict.pair_model: the drug/gene pair model r_AB = c0 (d_A + d_B) + v_A + v_B, hyperparameters by
    exact leave-one-pair-out error."""

    @staticmethod
    def _problem(c0=0.7, n_ent=7, p=5, noise=0.05, seed=0, correction=0.0):
        rng = np.random.default_rng(seed)
        ents = [f"e{i}" for i in range(n_ent)]
        d = {e: rng.normal(size=p) for e in ents}
        v = {e: correction * rng.normal(size=p) for e in ents}
        pairs = [(a, b) for i, a in enumerate(ents) for b in ents[i + 1:]]
        obs = [(a, b, c0 * (d[a] + d[b]) + v[a] + v[b] + noise * rng.normal(size=p)) for a, b in pairs]
        return d, obs

    @staticmethod
    def _var(d, obs, single=0.01, pair=0.01):
        p = len(next(iter(d.values())))
        return {e: np.full(p, single) for e in d}, [np.full(p, pair) for _ in obs]

    @classmethod
    def _fit(cls, d, obs, **kw):
        from ping.predict.pair_model import fit_pair_model

        sv, pv = cls._var(d, obs)
        kw.setdefault("precision", np.eye(len(next(iter(d.values())))))
        return fit_pair_model(d, obs, single_variance=sv, pair_variance=pv, **kw)

    @staticmethod
    def _omega(p, seed=1):
        """A well-conditioned, non-diagonal precision matrix."""
        A = np.random.default_rng(seed).normal(size=(p, p))
        return A @ A.T / p + np.eye(p)

    @staticmethod
    def _graph_problem(pairs, n_ent, p=4, seed=0, zero=()):
        rng = np.random.default_rng(seed)
        d = {f"e{i}": rng.normal(size=p) for i in range(n_ent)}
        for e in zero:
            d[e] = np.zeros(p)
        obs = [(a, b, 0.8 * (d[a] + d[b]) + 0.3 * rng.normal(size=p)) for a, b in pairs]
        return d, obs

    @staticmethod
    def _dose_problem(seed=0, p=4, noise=0.05):
        """Two drugs at four doses each; each drug's correction varies smoothly with log dose."""
        rng = np.random.default_rng(seed)
        doses = ["0p1", "1", "10", "100"]
        d, v = {}, {}
        for drug in ("A", "B"):
            base, slope = rng.normal(size=p), rng.normal(size=p)
            for k, dose in enumerate(doses):
                d[f"{drug}@{dose}"] = (k + 1) * base / 4 + 0.1 * rng.normal(size=p)
                v[f"{drug}@{dose}"] = 0.3 * slope * k / 3
        pairs = [(f"A@{x}", f"B@{y}") for x in doses for y in doses]
        obs = [(a, b, 0.8 * (d[a] + d[b]) + v[a] + v[b] + noise * rng.normal(size=p)) for a, b in pairs]
        return d, obs

    @staticmethod
    def _dense_model(d, obs, sv, pv, K, la, lo, s2, rho):
        """The model written out directly (identity precision): the departures' covariance, the cross-covariance of
        (c0 - 1, every v_e) with them, and the departures."""
        ents = sorted(d)
        pos = {e: i for i, e in enumerate(ents)}
        p = len(d[ents[0]])
        D = np.vstack([d[e] for e in ents])
        U = D / np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-12)
        Q = [np.eye(p) - np.outer(u, u) for u in U]
        sbar2 = (D ** 2).sum(1).mean() / p
        K = np.eye(len(ents)) if K is None else K
        cov_v = lambda e, f: K[e, f] * (la * np.outer(D[e], D[f]) + lo * sbar2 * Q[e] @ Q[f])
        n = len(obs)
        S = [d[a] + d[b] for a, b, _ in obs]
        ref = 2 * (D ** 2).sum(1).mean()
        C = np.zeros((n * p, n * p))
        cross_c = np.zeros(n * p)
        cross_v = {e: np.zeros((p, n * p)) for e in ents}
        for i, (a, b, _) in enumerate(obs):
            for j, (x, y, _) in enumerate(obs):
                block = np.outer(S[i], S[j])
                for e in (a, b):
                    for f in (x, y):
                        block = block + cov_v(pos[e], pos[f])
                C[i * p:(i + 1) * p, j * p:(j + 1) * p] = block
            g = max((S[i] ** 2).sum() / ref, 1e-6)
            C[i * p:(i + 1) * p, i * p:(i + 1) * p] += np.diag(pv[i] + sv[a] + sv[b]) + s2 * g ** rho * np.eye(p)
            cross_c[i * p:(i + 1) * p] = S[i]
            for e in ents:
                cross_v[e][:, i * p:(i + 1) * p] = cov_v(pos[e], pos[a]) + cov_v(pos[e], pos[b])
        t = np.concatenate([r - s for (_, _, r), s in zip(obs, S)])
        return C, cross_c, cross_v, t

    @pytest.mark.parametrize("shape", ["complete", "hub", "sparse", "single", "dose"])
    def test_latent_computation_matches_the_dense_gaussian(self, shape):
        """Posterior means of c0 and the corrections and the leave-one-pair-out errors, from both the per-pair and
        the vectorized latent computation, equal the dense Gaussian written out from the model's definition, at
        arbitrary hyperparameters: all-pairs panels, a hub design (every pair shares one of two partners), a sparse
        graph with an entity in no pair and a zero-effect entity, a single pair, and a non-diagonal dose kernel."""
        from ping.predict.pair_model import _Problem, dose_entity_kernels

        K = None
        if shape == "complete":
            d, obs = self._graph_problem([(f"e{i}", f"e{j}") for i in range(6) for j in range(i + 1, 6)], 6)
        elif shape == "hub":
            d, obs = self._graph_problem([(f"e{i}", h) for i in range(2, 12) for h in ("e0", "e1")], 12)
        elif shape == "sparse":
            pairs = [("e0", "e1"), ("e1", "e2"), ("e2", "e3"), ("e3", "e0"), ("e4", "e5"), ("e1", "e5"), ("e2", "e6")]
            d, obs = self._graph_problem(pairs, 8, zero=("e6",))
        elif shape == "single":
            d, obs = self._graph_problem([("e0", "e1")], 3)
        else:
            d, obs = self._dose_problem(seed=3)
            K = dose_entity_kernels(sorted(d), (1.0,))[0].loc[sorted(d), sorted(d)].to_numpy()
        rng = np.random.default_rng(5)
        p = len(next(iter(d.values())))
        sv = {e: rng.uniform(0.0, 0.05, p) for e in d}
        pv = [rng.uniform(0.0, 0.05, p) for _ in obs]
        prob = _Problem(d, sv, obs, pv, np.eye(p), K)
        for la, lo, s2, rho in [(0.2, 0.05, 0.1, 0.5), (3.0, 1e-4, 0.02, 0.0), (1e-3, 2.0, 0.5, 1.0)]:
            C, cross_c, cross_v, t = self._dense_model(d, obs, sv, pv, K, la, lo, s2, rho)
            latent, loo = prob.posterior(la, lo, s2, rho, need_loo=True)
            assert prob.loo_errors(la, lo, s2, rho) == pytest.approx(loo, rel=1e-8, abs=1e-12)
            alpha = np.linalg.solve(C, t)
            c0, v = prob.parameters(latent, la, lo)
            assert c0 == pytest.approx(1.0 + cross_c @ alpha, rel=1e-8)
            for e, x in v.items():
                assert x == pytest.approx(cross_v[e] @ alpha, rel=1e-7, abs=1e-10)
            Cinv = np.linalg.inv(C)
            n = len(obs)
            for i in range(n):
                block = Cinv[i * p:(i + 1) * p, i * p:(i + 1) * p]
                assert loo[i] == pytest.approx(np.linalg.solve(block, alpha[i * p:(i + 1) * p]), rel=1e-7, abs=1e-10)

    @pytest.mark.parametrize("shape", ["hub", "sparse", "star", "dose"])
    def test_loo_gradient_matches_finite_differences(self, shape):
        """loo_objective's exact gradient in (log lambda_along, log lambda_orth, log sigma2, rho) equals central
        finite differences of the summed squared leave-one-pair-out error, with a non-diagonal precision (so the
        pairs' noise covariances are not diagonal): with and without non-core entities, and with a dose kernel."""
        from ping.predict.pair_model import _Problem, dose_entity_kernels

        K = None
        if shape == "hub":
            d, obs = self._graph_problem([(f"e{i}", h) for i in range(2, 9) for h in ("e0", "e1")], 9)
        elif shape == "sparse":
            pairs = [("e0", "e1"), ("e1", "e2"), ("e2", "e3"), ("e3", "e0"), ("e4", "e5"), ("e1", "e5"), ("e2", "e6")]
            d, obs = self._graph_problem(pairs, 8, zero=("e6",))
        elif shape == "star":
            d, obs = self._graph_problem([("e0", f"e{i}") for i in range(1, 7)] + [("e1", "e2"), ("e3", "e4")], 7)
        else:
            d, obs = self._dose_problem(seed=3)
            K = dose_entity_kernels(sorted(d), (1.0,))[0].loc[sorted(d), sorted(d)].to_numpy()
        rng = np.random.default_rng(5)
        p = len(next(iter(d.values())))
        sv = {e: rng.uniform(0.0, 0.05, p) for e in d}
        pv = [rng.uniform(0.0, 0.05, p) for _ in obs]
        prob = _Problem(d, sv, obs, pv, self._omega(p), K)

        def F(th):
            return float((prob.loo_errors(np.exp(th[0]), np.exp(th[1]), np.exp(th[2]), th[3]) ** 2).sum())

        for h in [(0.2, 0.05, 0.1, 0.5), (1e-3, 2.0, 0.5, 1.0)]:
            th = np.array([np.log(h[0]), np.log(h[1]), np.log(h[2]), h[3]])
            value, grad = prob.loo_objective(*h)
            assert value == pytest.approx(F(th), rel=1e-10)
            fd = np.array([(F(th + 1e-5 * np.eye(4)[k]) - F(th - 1e-5 * np.eye(4)[k])) / 2e-5 for k in range(4)])
            assert grad == pytest.approx(fd, rel=1e-5, abs=1e-7 * np.abs(fd).max())

    def test_precision_metric_is_euclidean_fit_in_whitened_coordinates(self):
        """Fitting in the metric of Omega = fitting the Euclidean model on z = x Omega^(1/2) and mapping back:
        same c0 and leave-one-out error, corrections times Omega^(-1/2) (no measurement variance, so the two
        problems are the same)."""
        from ping.predict.pair_model import fit_pair_model, precision_root

        d, obs = self._problem(n_ent=6, p=4, correction=0.4, noise=0.1)
        omega = self._omega(4)
        root, inv_root = precision_root(omega)
        dw = {e: x @ root for e, x in d.items()}
        obsw = [(a, b, r @ root) for a, b, r in obs]
        zero_s, zero_p = self._var(d, obs, 0.0, 0.0)
        fit = fit_pair_model(d, obs, single_variance=zero_s, pair_variance=zero_p, precision=omega)
        ref = fit_pair_model(dw, obsw, single_variance=zero_s, pair_variance=zero_p, precision=np.eye(4))
        assert fit.c0 == pytest.approx(ref.c0, rel=1e-8)
        assert fit.loo_error == pytest.approx(ref.loo_error, rel=1e-8)
        for e, v in ref.corrections.items():
            assert fit.corrections[e] == pytest.approx(v @ inv_root, rel=1e-6, abs=1e-10)

    def test_loco_matches_refitting_each_fold(self):
        from ping.predict.pair_model import loco_pair_predictions

        d, obs = self._problem(n_ent=5, p=3, correction=0.5, noise=0.2)
        omega = self._omega(3)
        sv, pv = self._var(d, obs)
        fast, folds = loco_pair_predictions(d, obs, single_variance=sv, pair_variance=pv, precision=omega)
        for h, (a, b, _) in enumerate(obs[:3]):
            keep = [i for i in range(len(obs)) if i != h]
            slow = self._fit(d, [obs[i] for i in keep], precision=omega)
            assert fast[h] == pytest.approx(slow.predict([(a, b)])[0], rel=1e-10)
            assert folds[h]["sigma2"] == pytest.approx(slow.sigma2, rel=1e-10)

    def test_parallel_runs_equal_serial_runs(self, monkeypatch):
        """Folds and (kernel, start) searches run in worker processes when OMP_NUM_THREADS allows several; the results
        are exactly those of a serial run, including the dose-kernel choice."""
        from ping.predict.pair_model import dose_entity_kernels, fit_pair_model, loco_pair_predictions

        d, obs = self._dose_problem(seed=2)
        sv, pv = self._var(d, obs)
        kw = dict(single_variance=sv, pair_variance=pv, precision=np.eye(len(next(iter(d.values())))),
                  entity_kernels=dose_entity_kernels(sorted(d)))
        runs = []
        for threads in ("1", "3"):
            monkeypatch.setenv("OMP_NUM_THREADS", threads)
            fit = fit_pair_model(d, obs, **kw)
            runs.append((loco_pair_predictions(d, obs[:6], **{**kw, "pair_variance": pv[:6]}), fit))
        (loco1, fit1), (loco3, fit3) = runs
        assert np.array_equal(loco1[0], loco3[0]) and loco1[1] == loco3[1]
        assert fit1.hyperparameters() == fit3.hyperparameters()
        assert all(np.array_equal(fit1.corrections[e], fit3.corrections[e]) for e in fit1.corrections)

    def test_predicts_held_out_pairs_drawn_from_the_model(self):
        """Data drawn from the model with known corrections and c0 (hub design, 400 training pairs): the fit recovers
        c0, and on fresh pairs of the same entities it predicts the noise-free response far better than the additive
        sum or the shared retention alone."""
        from ping.predict.pair_model import fit_pair_model

        rng = np.random.default_rng(11)
        p, la, lo, s2, c0 = 6, 0.25, 0.05, 0.02, 0.7
        ents = ["h0", "h1"] + [f"g{i}" for i in range(200)]
        d = {e: rng.normal(size=p) * (3.0 if e.startswith("h") else 1.0) for e in ents}
        sbar2 = np.mean([(x ** 2).sum() for x in d.values()]) / p
        v = {}
        for e, x in d.items():
            u = x / np.linalg.norm(x)
            v[e] = rng.normal(0, np.sqrt(la)) * x + (np.eye(p) - np.outer(u, u)) @ rng.normal(0, np.sqrt(lo * sbar2), p)
        meas = 0.01
        obs = [(g, h, c0 * (d[g] + d[h]) + v[g] + v[h] + rng.normal(0, np.sqrt(3 * meas + s2), p))
               for g in ents[2:] for h in ("h0", "h1")]
        inputs = {"single_variance": {e: np.full(p, meas) for e in d}, "pair_variance": [np.full(p, meas)] * len(obs),
                  "precision": np.eye(p)}
        fit = fit_pair_model(d, obs, **inputs)
        shared = fit_pair_model(d, obs, corrections=False, **inputs)
        # c0 and the along corrections share the retention (each entity keeps c0 + gamma_e of its effect), so the
        # identified quantity is the typical retention c0 + mean gamma_e.
        gamma = [x @ d[e] / (d[e] @ d[e]) for e, x in fit.corrections.items()]
        assert fit.typical_retention == pytest.approx(fit.c0 + np.mean(gamma), rel=1e-10)
        assert fit.typical_retention == pytest.approx(c0, abs=0.1)
        fresh = [(g, f"g{(int(g[1:]) + 1) % 200}") for g in ents[2:52]]
        truth = np.vstack([c0 * (d[a] + d[b]) + v[a] + v[b] for a, b in fresh])
        err = lambda pred: ((pred - truth) ** 2).sum()
        additive = np.vstack([d[a] + d[b] for a, b in fresh])
        assert err(fit.predict(fresh)) < 0.5 * err(shared.predict(fresh))
        assert err(fit.predict(fresh)) < 0.2 * err(additive)

    def test_absent_orthogonal_correction_is_shrunk_relative_to_the_along_one(self):
        """Corrections purely along each entity's own effect: the orthogonal variance chosen is far smaller than the
        along one, and the fitted corrections lie almost entirely along each entity's own effect."""
        from ping.predict.pair_model import fit_pair_model

        rng = np.random.default_rng(12)
        p = 6
        ents = ["h0", "h1"] + [f"g{i}" for i in range(150)]
        d = {e: rng.normal(size=p) for e in ents}
        gamma = {e: rng.normal(0, 0.5) for e in ents}
        obs = [(g, h, (1 + gamma[g]) * d[g] + (1 + gamma[h]) * d[h] + rng.normal(0, 0.05, p))
               for g in ents[2:] for h in ("h0", "h1")]
        fit = fit_pair_model(d, obs, single_variance={e: np.full(p, 1e-4) for e in d},
                             pair_variance=[np.full(p, 1e-4)] * len(obs), precision=np.eye(p))
        assert fit.lambda_orth < 0.1 * fit.lambda_along
        along = [abs(v @ d[e]) / (np.linalg.norm(v) * np.linalg.norm(d[e])) for e, v in fit.corrections.items()]
        assert np.median(along) > 0.95

    def test_identity_entity_kernel_is_the_default_model(self):
        from ping.predict.pair_model import dose_entity_kernels

        d, obs = self._dose_problem()
        omega = self._omega(4)
        identity = [dose_entity_kernels(sorted(d), (0.0,))[0]]
        ref = self._fit(d, obs, precision=omega)
        fit = self._fit(d, obs, precision=omega, entity_kernels=identity)
        pairs = [(a, b) for a, b, _ in obs]
        assert fit.loo_error == pytest.approx(ref.loo_error, rel=1e-10)
        assert fit.predict(pairs) == pytest.approx(ref.predict(pairs), rel=1e-8, abs=1e-10)

    def test_dose_kernel_borrows_for_doses_without_training_pairs(self):
        """A dose with no training pair gets a correction from the drug's other doses (zero without a kernel)."""
        from ping.predict.pair_model import dose_entity_kernels

        d, obs = self._dose_problem(noise=0.01)
        train = [o for o in obs if "A@10" not in o[:2]]
        held = [(a, b) for a, b, _ in obs if a == "A@10"]
        truth = np.vstack([r for a, b, r in obs if a == "A@10"])
        plain = self._fit(d, train)
        kern = self._fit(d, train, entity_kernels=dose_entity_kernels(sorted(d)))
        assert "A@10" not in plain.corrections and "A@10" in kern.corrections
        assert ((kern.predict(held) - truth) ** 2).sum() < ((plain.predict(held) - truth) ** 2).sum()

    def test_hub_design_scales_with_the_cover_not_the_pairs(self):
        """With every pair sharing one of two partners the core is c0 plus those two entities, whatever the number
        of pairs: a 600-pair fit with 30 programs, hyperparameters included, finishes in well under a minute."""
        import time

        d, obs = self._graph_problem([(f"e{i}", h) for i in range(2, 302) for h in ("e0", "e1")], 302, p=30)
        started = time.time()
        fit = self._fit(d, obs)
        assert time.time() - started < 60
        assert fit.c0 == pytest.approx(0.8, abs=0.1)

    def test_retention_only_model_has_no_corrections(self):
        """corrections=False: every v_e = 0, both lambdas exactly 0, and the prediction is c0 times the additive sum,
        with c0 still estimated."""
        d, obs = self._problem(c0=0.6)
        fit = self._fit(d, obs, corrections=False)
        assert fit.corrections == {} and fit.lambda_along == 0.0 and fit.lambda_orth == 0.0
        assert fit.typical_retention == fit.c0
        assert fit.c0 == pytest.approx(0.6, abs=0.1)
        assert fit.predict([("e0", "e1")])[0] == pytest.approx(fit.c0 * (d["e0"] + d["e1"]), rel=1e-12)

    def test_degenerate_training_sets(self):
        """No training pair: the additive model (c0 = 1, no corrections). One pair: finite hyperparameters and
        predictions."""
        rng = np.random.default_rng(0)
        singles = {name: rng.normal(size=6) for name in "abc"}
        none = self._fit(singles, [])
        assert none.c0 == 1.0 and none.corrections == {}
        one = self._fit(singles, [("a", "b", rng.normal(size=6))])
        assert np.isfinite([one.c0, one.lambda_along, one.lambda_orth, one.sigma2, one.rho, one.loo_error]).all()
        assert np.isfinite(one.predict([("a", "c")])).all()

    def test_rejects_self_pairs_and_missing_variances(self):
        """A single-entity condition must not be encoded as an (x, x) pair (it would be predicted as twice its own
        effect plus a self-pair correction); every training entity and pair needs its measurement variance."""
        from ping.predict.pair_model import fit_pair_model

        d, obs = self._problem()
        with pytest.raises(ValueError, match="is not a pair"):
            self._fit(d, obs + [("e0", "e0", obs[0][2])])
        with pytest.raises(ValueError, match="is not a pair"):
            self._fit(d, obs).predict([("e0", "e0")])
        sv, pv = self._var(d, obs)
        with pytest.raises(ValueError, match="no single-effect variance"):
            fit_pair_model(d, obs, single_variance={k: x for k, x in sv.items() if k != "e1"}, pair_variance=pv,
                           precision=np.eye(5))
        with pytest.raises(ValueError, match="one entry per training pair"):
            fit_pair_model(d, obs, single_variance=sv, pair_variance=pv[:-1], precision=np.eye(5))


class TestPredictCliPairModel:
    """`ping predict interaction-pairs` / `new-drug-descriptor` default to the pair model (ping.predict.pair_model)."""

    @staticmethod
    def _panel(tmp_path, n_drugs=6, p=4, seed=0):
        rng = np.random.default_rng(seed)
        drugs = [f"d{i}" for i in range(n_drugs)]
        effects = {d: rng.normal(size=p) for d in drugs}
        rows, meta = {}, []
        for d in drugs:
            rows[f"s_{d}"] = effects[d]
            meta.append({"sample_id": f"s_{d}", "panel_role": "single", "drug_a": d, "drug_b": "",
                         "drug_category_a": "x", "drug_category_b": ""})
        for i, a in enumerate(drugs[:-1]):  # the last drug is in no pair
            for b in drugs[i + 1:-1]:
                rows[f"p_{a}_{b}"] = 0.8 * (effects[a] + effects[b]) + 0.05 * rng.normal(size=p)
                meta.append({"sample_id": f"p_{a}_{b}", "panel_role": "pair", "drug_a": a, "drug_b": b,
                             "drug_category_a": "x", "drug_category_b": "x"})
        responses = pd.DataFrame(rows, index=[f"P{k}" for k in range(p)]).T
        responses.to_csv(tmp_path / "responses.csv")
        # Every row's measurement variance: the pairs' added noise.
        pd.DataFrame(0.05 ** 2, index=responses.index, columns=responses.columns).to_csv(
            tmp_path / "responses_variance.csv")
        pd.DataFrame(meta).set_index("sample_id").to_csv(tmp_path / "meta.csv")
        descriptors = pd.DataFrame(rng.integers(0, 2, size=(n_drugs, 16)), index=drugs)
        descriptors.to_csv(tmp_path / "descriptors.csv")
        A = rng.normal(size=(p, p))
        omega = pd.DataFrame(A @ A.T / p + np.eye(p), index=responses.columns, columns=responses.columns)
        omega.to_csv(tmp_path / "precision.csv")
        return effects, responses

    @staticmethod
    def _parse(monkeypatch, argv):
        import sys

        from ping.predict.args import parse_args

        monkeypatch.setattr(sys, "argv", ["ping-predict", *argv])
        return parse_args()

    def test_interaction_pairs_default_is_loco_pair_model(self, tmp_path, monkeypatch):
        from ping.predict.modes import run_interaction_pairs
        from ping.predict.pair_model import loco_pair_predictions

        effects, responses = self._panel(tmp_path)
        args = self._parse(monkeypatch, ["interaction-pairs", "--responses", str(tmp_path / "responses.csv"),
                                         "--response-variance", str(tmp_path / "responses_variance.csv"),
                                         "--pair-metadata", str(tmp_path / "meta.csv"),
                                         "--precision", str(tmp_path / "precision.csv"),
                                         "--output-dir", str(tmp_path / "out")])
        summary = run_interaction_pairs(args)
        assert summary["prediction_model"] == "pair_model"
        assert summary["pair_model_fit"]["c0"] == pytest.approx(0.8, abs=0.1)

        pairs = responses.loc[[i for i in responses.index if i.startswith("p_")]]
        triples = [(i.split("_")[1], i.split("_")[2], pairs.loc[i].to_numpy()) for i in pairs.index]
        omega = pd.read_csv(tmp_path / "precision.csv", index_col=0).to_numpy()
        p = responses.shape[1]
        expected, _ = loco_pair_predictions(effects, triples, single_variance={d: np.full(p, 0.05 ** 2) for d in effects},
                                            pair_variance=[np.full(p, 0.05 ** 2)] * len(triples), precision=omega)
        got = pd.read_csv(tmp_path / "out" / "interaction_predicted_response.csv", index_col=0).loc[pairs.index]
        # The CLI orders the combinations its own way; the leave-one-out objective is nearly flat along the joint scale
        # of the variances, so summation order moves the optimum slightly (predictions agree to ~1e-5).
        assert got.to_numpy() == pytest.approx(expected, rel=1e-3, abs=1e-6)

    def test_new_drug_fit_all_pairs_use_pair_model(self, tmp_path, monkeypatch):
        from ping.predict.modes import run_new_drug_descriptor
        from ping.predict.pair_model import fit_pair_model

        effects, responses = self._panel(tmp_path)
        # d0 becomes a new drug: drop its single and its pairs from the observed panel
        keep = [i for i in responses.index if "d0" not in i]
        responses.loc[keep].to_csv(tmp_path / "responses_train.csv")
        args = self._parse(monkeypatch, ["new-drug-descriptor", "--responses", str(tmp_path / "responses_train.csv"),
                                         "--response-variance", str(tmp_path / "responses_variance.csv"),
                                         "--pair-metadata", str(tmp_path / "meta.csv"),
                                         "--precision", str(tmp_path / "precision.csv"),
                                         "--descriptors", str(tmp_path / "descriptors.csv"),
                                         "--cv", "fit-all", "--predict-drugs", "d0",
                                         "--output-dir", str(tmp_path / "out")])
        run_new_drug_descriptor(args)

        observed = responses.loc[keep]
        singles = {d: observed.loc[f"s_{d}"].to_numpy() for d in effects if d != "d0"}
        triples = [(i.split("_")[1], i.split("_")[2], observed.loc[i].to_numpy()) for i in keep if i.startswith("p_")]
        p = observed.shape[1]
        fit = fit_pair_model(singles, triples, single_variance={d: np.full(p, 0.05 ** 2) for d in singles},
                             pair_variance=[np.full(p, 0.05 ** 2)] * len(triples),
                             precision=pd.read_csv(tmp_path / "precision.csv", index_col=0).to_numpy())
        out = tmp_path / "out"
        predicted = pd.read_csv(out / "predicted_response.csv", index_col=0)
        new_single = predicted.loc["prospective:d0__single"].to_numpy()
        for partner in ("d1", "d5"):  # d1 has a fitted correction, d5 (in no pair) does not
            expected = fit.c0 * (new_single + singles[partner]) + fit.corrections.get(partner, 0.0)
            # As above: the CLI's pair order moves the optimum along the nearly flat joint scale of the variances.
            assert predicted.loc[f"prospective:d0__pair:{partner}"].to_numpy() == pytest.approx(expected, rel=1e-3)

    def test_new_drug_lodo_runs_with_pair_model(self, tmp_path, monkeypatch):
        from ping.predict.modes import run_new_drug_descriptor

        self._panel(tmp_path)
        args = self._parse(monkeypatch, ["new-drug-descriptor", "--responses", str(tmp_path / "responses.csv"),
                                         "--response-variance", str(tmp_path / "responses_variance.csv"),
                                         "--pair-metadata", str(tmp_path / "meta.csv"),
                                         "--precision", str(tmp_path / "precision.csv"),
                                         "--descriptors", str(tmp_path / "descriptors.csv"),
                                         "--output-dir", str(tmp_path / "out")])
        summary = run_new_drug_descriptor(args)
        folds = pd.read_csv(tmp_path / "out" / "pair_model_by_fold.csv")
        assert len(folds) == 5  # one per drug that is in a pair
        assert np.isfinite(summary["by_prediction_role"]["pair"]["mean_cosine"])

