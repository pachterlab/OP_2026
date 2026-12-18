"""ping predict dosage-interaction mode.

Predicts two-drug PBMC dosage-combination responses by leave-one-combination-out cross-validation, comparing:

- ``additive_baseline``: the sum of the two single-dose responses (no interaction term).
- ``pair_model``: PING's pair model (``ping.predict.pair_model``) with each drug at each dose as one perturbation --
  its single effect is the grid's partner-at-zero response -- and each dose combination as one pair:
  ``r(c1, c2) = c0 (d1(c1) + d2(c2)) + v1(c1) + v2(c2)``, fit separately on each grid in the precision metric of
  ``--precision``. The per-dose corrections are correlated across a drug's doses by a squared-exponential kernel in
  log10 dose (``dose_entity_kernels``), whose length scale is chosen by the same exact leave-one-pair-out error as
  the pair model's other hyperparameters, so a dose with few or no training combinations borrows from the drug's other doses.
  Each single dose and combination carries its measurement variance (``--response-variance``).
- ``pair_model_no_dose_kernel``: the same model with independent per-dose corrections (identity kernel), the ablation
  of the dose kernel.
- ``dspin_joint_fit_gamma`` / ``dspin_joint_fit_gamma_unscaled``: D-SPIN's own dose-response model, reimplemented
  exactly as their STAR Methods describes -- one joint 8-parameter ``scipy.optimize.curve_fit`` per program
  (``dosage_curves.fit_joint_interaction``) over *all* training data (single-drug marginals plus the training-fold
  combo points together, matching the paper's "trained ... on these combination conditions together with all the
  single-drug dosage response data"). The two labels are the paper's two textually inconsistent readings of the
  interaction term (see ``dosage_curves`` module docstring: a beta-scaled narrative equation vs. the unscaled
  equation the paper says was the literal ``curve_fit`` input); both are reported since D-SPIN's public code release
  doesn't resolve which one they actually ran. The beta-scaled reading is the reported D-SPIN (timing, training-size
  sweep): the unscaled one can diverge on a held-out combination at the top of both dose ranges. The single-drug
  sigmoid fits
  used to warm-start each fold's optimizer are fit once per grid from marginal data alone (never held out), so only
  the interaction fit itself is refit per fold. Unlike the other models, D-SPIN predicts a held-out point from its
  fitted equation, so its additive part is the jointly-fit sigmoid reconstruction rather than the raw single-dose
  values (reusing the raw values would no longer test the paper's method).

An optional training-set-size sweep (``--sparse-training-sizes``) refits the additive baseline, D-SPIN (beta-scaled)
and the pair model on random subsets of combinations (D-SPIN's own Fig. 7H ablation).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from ping.metrics import (
    clean_json,
    global_r2,
    relative_residual_norm,
    require_finite,
)
from ..dosage_curves import (
    evaluate_joint_interaction,
    evaluate_sigmoid,
    fit_joint_interaction,
    fit_single_drug_sigmoid,
)
from ..grids import (
    combination_dose_keys,
    dose_label,
    parse_grid,
    resolve_grid_specs,
    single_drug_marginal,
)
from ..conditions import mean_row_variance, read_response_variance
from ..pair_model import DOSE_LENGTHS, dose_entity_kernels, fit_pair_model, loco_pair_predictions
from ..reporting import (
    metrics_frame,
    read_matrix,
    summarize_metric_table,
    top_residual_programs,
)

_METRIC_COLUMNS = [
    "observed_norm",
    "predicted_norm",
    "residual_norm",
    "cosine_observed_predicted",
    "rmse",
    "relative_residual_norm",
    "r2_over_programs",
]

_MODEL_LABELS = (
    "additive_baseline",
    "pair_model",
    "pair_model_no_dose_kernel",
    "dspin_joint_fit_gamma",
    "dspin_joint_fit_gamma_unscaled",
)


def grid_pair_entities(grid: dict[tuple[float, float], np.ndarray], first_drug: str, second_drug: str,
                       combo_keys: list[tuple[float, float]]) -> tuple[dict[str, np.ndarray], list[tuple[str, str]]]:
    """The pair model's view of a dose grid: one entity ``'<drug>@<dose>'`` per drug and nonzero dose (single effect
    = the partner-at-zero response) and one pair per combination key, in ``combo_keys`` order."""
    singles: dict[str, np.ndarray] = {}
    pairs = []
    for d1, d2 in combo_keys:
        a, b = f"{first_drug}@{dose_label(d1)}", f"{second_drug}@{dose_label(d2)}"
        singles[a], singles[b] = grid[(d1, 0.0)], grid[(0.0, d2)]
        pairs.append((a, b))
    return singles, pairs


def grid_pair_variances(variance: pd.DataFrame, samples: dict[tuple[float, float], list[str]], first_drug: str,
                        second_drug: str, combo_keys: list[tuple[float, float]]
                        ) -> tuple[dict[str, np.ndarray], list[np.ndarray]]:
    """Measurement variances matching ``grid_pair_entities``: each single dose's and each combination's response
    is the mean of its replicate samples."""
    single_variance: dict[str, np.ndarray] = {}
    pair_variance = []
    for d1, d2 in combo_keys:
        a, b = f"{first_drug}@{dose_label(d1)}", f"{second_drug}@{dose_label(d2)}"
        single_variance[a] = mean_row_variance(variance, samples[(d1, 0.0)])
        single_variance[b] = mean_row_variance(variance, samples[(0.0, d2)])
        pair_variance.append(mean_row_variance(variance, samples[(d1, d2)]))
    return single_variance, pair_variance


def _sparse_pair_model_predictions(
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    singles: dict[str, np.ndarray],
    pairs: list[tuple[str, str]],
    observed_combo: np.ndarray,
    single_variance: dict[str, np.ndarray],
    pair_variance: list[np.ndarray],
    precision: np.ndarray,
) -> np.ndarray:
    """The pair model (with the dose kernel) fit on a combo subset plus every single dose, predicting the rest; with
    no training combos it is the additive baseline (c0 = 1, no corrections)."""
    fit = fit_pair_model(singles, [(*pairs[i], observed_combo[i]) for i in train_idx],
                         single_variance=single_variance, pair_variance=[pair_variance[i] for i in train_idx],
                         precision=precision, entity_kernels=dose_entity_kernels(sorted(singles)))
    return fit.predict([pairs[i] for i in test_idx])


def _sparse_joint_predictions(
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    combo_d1: np.ndarray,
    combo_d2: np.ndarray,
    observed_combo: np.ndarray,
    marg_c1: np.ndarray,
    marg_c2: np.ndarray,
    marg_y: np.ndarray,
    params1: np.ndarray,
    params2: np.ndarray,
    variant: str,
) -> np.ndarray:
    """Refit the joint model on marginals + a combo training subset, predict the rest.

    With zero training combos there is no data point where both drugs are
    simultaneously present, so the interaction column has no variation to
    identify gamma from either -- this reduces to the paper's stated gamma=0
    fallback, i.e. the plain sum of the two single-drug sigmoid curves fit
    from marginal data alone (no alpha term either, since alpha is only
    identifiable jointly with the interaction term in the paper's equation).
    """
    if len(train_idx) == 0:
        sgm1 = evaluate_sigmoid(combo_d1[test_idx], params1)
        sgm2 = evaluate_sigmoid(combo_d2[test_idx], params2)
        return sgm1 + sgm2
    train_c1 = np.concatenate([marg_c1, combo_d1[train_idx]])
    train_c2 = np.concatenate([marg_c2, combo_d2[train_idx]])
    train_y = np.vstack([marg_y, observed_combo[train_idx]])
    joint_params = fit_joint_interaction(
        train_c1, train_c2, train_y, variant=variant, init_params1=params1, init_params2=params2,
    )
    return evaluate_joint_interaction(combo_d1[test_idx], combo_d2[test_idx], joint_params, variant=variant)


def _sparse_joint_draw_summary(task: tuple) -> dict:
    """One sweep draw of D-SPIN's joint fit, for a worker process: fit on the marginals plus the draw's training
    combinations, predict the rest, summarise. Single-threaded linear algebra, so workers do not oversubscribe."""
    import threadpoolctl

    train_idx, combo_d1, combo_d2, observed_combo, marg_c1, marg_c2, marg_y, params1, params2 = task
    test_idx = np.setdiff1d(np.arange(len(combo_d1)), train_idx, assume_unique=True)
    with threadpoolctl.threadpool_limits(limits=1):
        predicted = _sparse_joint_predictions(train_idx, test_idx, combo_d1, combo_d2, observed_combo,
                                              marg_c1, marg_c2, marg_y, params1, params2, "beta_scaled")
    return _draw_summary(observed_combo[test_idx], predicted)


_SPARSE_CHECKPOINT_COLUMNS = [
    "grid", "model", "n_combo_train", "draw_label", "draw_index",
    "n_heldout", "mean_cosine", "global_r2", "mean_relative_residual_norm",
    "rrmse",
]


def load_sparse_sweep_checkpoint(checkpoint_path: Path) -> dict[tuple, dict]:
    """Load per-draw results already computed by a prior (possibly killed) run.

    Keyed by (grid, model, n_combo_train, draw_label, draw_index) so a
    resumed run can skip exactly the draws it already has -- the expensive
    unit of work here is one draw's ``curve_fit`` calls (seconds, on real
    30-program data), not a whole (grid, model, size) sweep (hours), so
    checkpointing at the (grid, model, size) level alone would lose most of
    a multi-hour run to a single interruption.
    """
    if not checkpoint_path.exists():
        return {}
    df = pd.read_csv(checkpoint_path)
    if "mean_relative_residual_norm" not in df.columns or "rrmse" not in df.columns:
        # A checkpoint without these metric columns: every cached row is
        # missing a field the code needs, so none of them can be reused.
        # Deleting (not just ignoring in-memory) is required:
        # _append_sparse_sweep_checkpoint_row only writes a header when the
        # file doesn't yet exist, so leaving the file in place would let this
        # run's appends land below a header with other columns, producing a
        # file with inconsistent column counts per row -- unreadable by any
        # later call to this function (e.g. for the next grid in the same run).
        checkpoint_path.unlink()
        return {}
    return {
        (row["grid"], row["model"], int(row["n_combo_train"]), row["draw_label"], int(row["draw_index"])): {
            "n_heldout": int(row["n_heldout"]),
            "mean_cosine": float(row["mean_cosine"]),
            "global_r2": float(row["global_r2"]),
            "mean_relative_residual_norm": float(row["mean_relative_residual_norm"]),
            "rrmse": float(row["rrmse"]),
        }
        for _, row in df.iterrows()
    }


def _append_sparse_sweep_checkpoint_row(checkpoint_path: Path, row: dict) -> None:
    write_header = not checkpoint_path.exists()
    pd.DataFrame([row], columns=_SPARSE_CHECKPOINT_COLUMNS).to_csv(
        checkpoint_path, mode="a", header=write_header, index=False
    )


def _draw_summary(observed_test: np.ndarray, predicted_test: np.ndarray) -> dict:
    """Cheap per-draw metrics only (no bootstrap/permutation) -- the CI for a
    (grid, model, size) row is computed once, cheaply, by resampling over the
    many per-draw summaries themselves (see ``_bootstrap_over_draws``), not
    per draw.
    """
    return {
        "n_heldout": int(observed_test.shape[0]),
        "mean_cosine": float(cosine_per_row(observed_test, predicted_test).mean()),
        "global_r2": float(global_r2(observed_test, predicted_test)),
        "mean_relative_residual_norm": float(
            relative_residual_norm_per_row(observed_test, predicted_test).mean()
        ),
        # Pooled relative RMSE = ||O-P||_F / ||O||_F, the project-wide RRMSE
        # (matches reporting.summarize_metric_table's "rrmse" column, which is
        # ping.metrics.relative_residual_norm on the flattened arrays).
        "rrmse": float(relative_residual_norm(observed_test, predicted_test)),
    }


def cosine_per_row(observed: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    dots = np.einsum("ij,ij->i", observed, predicted)
    denom = np.linalg.norm(observed, axis=1) * np.linalg.norm(predicted, axis=1)
    return np.where(denom > 0, dots / np.maximum(denom, np.finfo(float).eps), np.nan)


def relative_residual_norm_per_row(observed: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Per-condition ``||observed-predicted|| / ||observed||``, matching
    ``ping.predict.reporting.metrics_frame``'s ``relative_residual_norm``
    column exactly (there computed per-row in a Python loop; vectorized here
    since this runs inside per-draw sweep loops, not once per LOCO fold)."""
    resid_norm = np.linalg.norm(observed - predicted, axis=1)
    obs_norm = np.linalg.norm(observed, axis=1)
    return np.where(obs_norm > 0, resid_norm / np.maximum(obs_norm, np.finfo(float).eps), np.nan)


def _bootstrap_over_draws(values: np.ndarray, n_bootstrap: int, rng: np.random.Generator) -> tuple[float, float]:
    """Percentile CI by resampling *draws* (not individual held-out points).

    Each draw is itself already a summary over one random combo subset's
    held-out points, so resampling draws captures uncertainty over which
    subset was trained on -- the quantity D-SPIN's own Fig. 7H ablation
    varies -- without needing each draw's raw per-point predictions (which
    checkpointing deliberately doesn't retain, to keep the checkpoint file
    small).
    """
    finite = values[np.isfinite(values)]
    if len(finite) < 2:
        return float("nan"), float("nan")
    idx = rng.integers(0, len(finite), size=(n_bootstrap, len(finite)))
    means = finite[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def sparse_training_sweep_for_grid(
    grid_name: str,
    rng: np.random.Generator,
    sizes: list[int],
    n_repeats: int,
    combo_d1: np.ndarray,
    combo_d2: np.ndarray,
    additive_combo: np.ndarray,
    observed_combo: np.ndarray,
    marg_c1: np.ndarray,
    marg_c2: np.ndarray,
    marg_y: np.ndarray,
    params1: np.ndarray,
    params2: np.ndarray,
    pair_singles: dict[str, np.ndarray],
    pair_entities: list[tuple[str, str]],
    pair_single_variance: dict[str, np.ndarray],
    pair_variance: list[np.ndarray],
    precision: np.ndarray,
    checkpoint_path: Path,
    models_to_run: list[str] | None = None,
    n_jobs: int = 1,
) -> list[dict]:
    """D-SPIN's own ablation (Fig. 7H): accuracy vs. number of combo conditions
    used for training, as distinct from this module's main leave-one-out
    evaluation (which always trains on all-but-one combo point -- a much
    more data-rich regime than the paper's headline "how few combos suffice"
    claim). Also includes PING's pair model with the dose kernel
    (``pair_model``) in the same sweep, so PING's own sensitivity to
    training-set size can be read off directly rather than left as an open
    question about a comparison D-SPIN's paper never ran.
    For each training size, draws ``n_repeats`` random combo subsets of that
    size (without replacement within a draw), fits each model on marginals +
    that subset, and predicts every held-out remaining combo point -- unless
    the size has ``comb(n_combo, size) <= n_repeats`` distinct possible
    subsets in total (e.g. size 1 has exactly ``n_combo`` of them), in which
    case every subset is enumerated exactly once instead of drawn randomly
    (random draws with replacement *across* draws would then mostly
    re-evaluate the same handful of subsets, each deterministic given its
    training indices, adding Monte Carlo noise over an already-small, fully
    known population for no benefit). Size 1 additionally reports the
    paper's own specific choice ("one combination at saturating dosages") as
    a separate labeled point, since that's the literal scenario the paper's
    0.72->0.84 cosine claim is about, not an arbitrary single combo.

    ``models_to_run``, if given, restricts evaluation to a subset of
    ``model_evaluators``' keys -- e.g. to add a new model to the sweep's
    output without repeating D-SPIN's expensive ``curve_fit`` calls: the
    random combo-subset draws below are generated once per ``(grid, size)``
    *before* the per-model loop and don't depend on which models are being
    evaluated, so the *same* draws are used by every model regardless of
    ``models_to_run`` -- results for a filtered subset stay directly
    comparable to a full run's, given the same ``rng`` seed and ``sizes``
    order. The caller is responsible for merging a filtered run's rows onto
    an existing full sweep's output rather than treating it as complete on
    its own (``run_dosage_interaction`` does this for
    ``dosage_sparse_training_sweep.csv``).

    Every individual draw's result is appended to ``checkpoint_path``
    immediately after it's computed (see ``load_sparse_sweep_checkpoint``),
    since the joint-fit model's ``curve_fit`` calls make a single draw take
    seconds on real data and a full sweep many hours -- a run interrupted
    partway resumes from its last completed draw instead of losing
    everything back to the start of the current (grid, model, size) triple.
    Draw indices are generated in a fixed order regardless of what's already
    checkpointed (the RNG stream always advances through every draw of every
    size, cheap ``rng.choice`` calls only), so which combo subset "draw k"
    means is identical across resumed runs given the same seed.

    ``n_jobs`` > 1 computes D-SPIN's draws (the only expensive ones) in that many worker processes. The draws and
    each draw's fit are the same as in a serial run; only the order of the checkpoint's rows differs.
    """
    n_combo = len(combo_d1)
    all_idx = np.arange(n_combo)
    saturating_idx = int(np.argmax(combo_d1 + combo_d2))
    existing = load_sparse_sweep_checkpoint(checkpoint_path)
    # Dedicated stream for the percentile-CI bootstrap below, split off `rng`
    # once per grid (before any size- or model-dependent logic) so it never
    # interleaves with combo-subset draw generation. Without this, adding or
    # removing a model from `model_evaluators` changes how much RNG state the
    # CI bootstrap consumes per size, which -- since `rng` is shared -- would
    # silently shift *later* sizes' random combo-subset draws too.
    bootstrap_rng = np.random.default_rng(int(rng.integers(0, 2**63)))

    model_evaluators = {
        "additive_baseline": lambda train_idx, test_idx: additive_combo[test_idx],
        "dspin_joint_fit_gamma": lambda train_idx, test_idx: _sparse_joint_predictions(
            train_idx, test_idx, combo_d1, combo_d2, observed_combo, marg_c1, marg_c2, marg_y,
            params1, params2, "beta_scaled",
        ),
        "pair_model": lambda train_idx, test_idx: _sparse_pair_model_predictions(
            train_idx, test_idx, pair_singles, pair_entities, observed_combo, pair_single_variance, pair_variance,
            precision,
        ),
    }
    if models_to_run is not None:
        model_evaluators = {k: v for k, v in model_evaluators.items() if k in models_to_run}

    def _get_or_compute(model_name, eval_fn, train_idx, draw_label, draw_index, n_combo_train):
        key = (grid_name, model_name, n_combo_train, draw_label, draw_index)
        cached = existing.get(key)
        if cached is not None:
            return cached
        test_idx = np.setdiff1d(all_idx, train_idx, assume_unique=True)
        predicted = eval_fn(train_idx, test_idx)
        summary = _draw_summary(observed_combo[test_idx], predicted)
        row = {"grid": grid_name, "model": model_name, "n_combo_train": n_combo_train,
               "draw_label": draw_label, "draw_index": draw_index, **summary}
        _append_sparse_sweep_checkpoint_row(checkpoint_path, row)
        existing[key] = summary
        return summary

    rows: list[dict] = []
    for size in sizes:
        if size < 0 or size >= n_combo:
            continue
        # Below n_repeats possible distinct size-`size` subsets (e.g. size=1 has
        # only n_combo of them -- the same count as the full-data point at
        # size=n_combo-1, by binomial symmetry C(n,1)=C(n,n-1)), random draws
        # with replacement *across* draws would mostly re-evaluate the same
        # handful of subsets (each subset's result is deterministic given its
        # training indices, so a repeat contributes zero new information) --
        # enumerate every subset exactly once instead, which is both exact
        # (no Monte Carlo noise over an already-small, fully known population)
        # and cheaper than n_repeats draws of a size-1 curve_fit. Labeled
        # "exhaustive" rather than "random" so a checkpoint's random-draw rows
        # are never matched by index -- exhaustive enumeration order has no
        # relation to the rng.choice draw order at the same index.
        exhaustive = math.comb(n_combo, size) <= n_repeats
        if size == 0:
            train_draws = [np.array([], dtype=int)]
        elif exhaustive:
            train_draws = [np.array(c) for c in combinations(range(n_combo), size)]
        else:
            train_draws = [rng.choice(n_combo, size=size, replace=False) for _ in range(n_repeats)]
        draw_label = "fixed" if size == 0 else ("exhaustive" if exhaustive else "random")
        saturating_train = np.array([saturating_idx]) if size == 1 else None

        for model_name, eval_fn in model_evaluators.items():
            if model_name == "dspin_joint_fit_gamma" and n_jobs > 1:
                labelled = [(draw_label, k, train_idx) for k, train_idx in enumerate(train_draws)]
                if saturating_train is not None:
                    labelled.append(("saturating", 0, saturating_train))
                missing = [(label, k, train_idx) for label, k, train_idx in labelled
                           if (grid_name, model_name, size, label, k) not in existing]
                if missing:
                    import multiprocessing
                    from concurrent.futures import ProcessPoolExecutor

                    tasks = [(train_idx, combo_d1, combo_d2, observed_combo, marg_c1, marg_c2, marg_y,
                              params1, params2) for _, _, train_idx in missing]
                    with ProcessPoolExecutor(max_workers=min(n_jobs, len(missing)),
                                             mp_context=multiprocessing.get_context("spawn")) as pool:
                        for (label, k, _), summary in zip(missing, pool.map(_sparse_joint_draw_summary, tasks)):
                            _append_sparse_sweep_checkpoint_row(checkpoint_path, {
                                "grid": grid_name, "model": model_name, "n_combo_train": size,
                                "draw_label": label, "draw_index": k, **summary})
                            existing[(grid_name, model_name, size, label, k)] = summary
            draw_summaries = [
                _get_or_compute(model_name, eval_fn, train_idx, draw_label, k, size)
                for k, train_idx in enumerate(train_draws)
            ]
            mean_cosines = np.array([s["mean_cosine"] for s in draw_summaries])
            global_r2s = np.array([s["global_r2"] for s in draw_summaries])
            rel_resids = np.array([s["mean_relative_residual_norm"] for s in draw_summaries])
            rrmses = np.array([s["rrmse"] for s in draw_summaries])
            cosine_ci = _bootstrap_over_draws(mean_cosines, 1000, bootstrap_rng)
            r2_ci = _bootstrap_over_draws(global_r2s, 1000, bootstrap_rng)
            rel_resid_ci = _bootstrap_over_draws(rel_resids, 1000, bootstrap_rng)
            rrmse_ci = _bootstrap_over_draws(rrmses, 1000, bootstrap_rng)
            row = {
                "grid": grid_name,
                "model": model_name,
                "n_combo_train": size,
                "n_repeats": len(train_draws),
                "n_pooled_predictions": int(sum(s["n_heldout"] for s in draw_summaries)),
                "mean_cosine": float(np.nanmean(mean_cosines)),
                "mean_cosine_ci_lower": cosine_ci[0],
                "mean_cosine_ci_upper": cosine_ci[1],
                "global_r2": float(np.nanmean(global_r2s)),
                "global_r2_ci_lower": r2_ci[0],
                "global_r2_ci_upper": r2_ci[1],
                "mean_relative_residual_norm": float(np.nanmean(rel_resids)),
                "mean_relative_residual_norm_ci_lower": rel_resid_ci[0],
                "mean_relative_residual_norm_ci_upper": rel_resid_ci[1],
                "rrmse": float(np.nanmean(rrmses)),
                "rrmse_ci_lower": rrmse_ci[0],
                "rrmse_ci_upper": rrmse_ci[1],
            }
            if saturating_train is not None:
                sat_summary = _get_or_compute(model_name, eval_fn, saturating_train, "saturating", 0, size)
                row["saturating_dose_mean_cosine"] = sat_summary["mean_cosine"]
                row["saturating_dose_global_r2"] = sat_summary["global_r2"]
                row["saturating_dose_mean_relative_residual_norm"] = sat_summary["mean_relative_residual_norm"]
                row["saturating_dose_rrmse"] = sat_summary["rrmse"]
            rows.append(row)
    return rows


def run_dosage_interaction(args: argparse.Namespace) -> dict:
    responses = read_matrix(args.responses)
    program_names = responses.columns.astype(str).tolist()

    precision_df = read_matrix(args.precision).reindex(index=program_names, columns=program_names)
    require_finite(
        "precision matrix (reindexed to response programs; NaNs indicate a program name "
        "present in --responses but missing from --precision)",
        precision_df.to_numpy(dtype=float),
    )
    precision = precision_df.to_numpy(dtype=float)
    variance = read_response_variance(args.response_variance, responses)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    grid_specs = resolve_grid_specs(args)
    sparse_training_sizes = (
        [int(s) for s in args.sparse_training_sizes.split(",") if s.strip()]
        if getattr(args, "sparse_training_sizes", None)
        else []
    )
    sparse_training_repeats = getattr(args, "sparse_training_repeats", 20)
    # Dedicated RNG stream for this one task, not shared with any other
    # stochastic step, so changing another step cannot shift these draws.
    sparse_training_rng = np.random.default_rng(getattr(args, "sparse_training_seed", 0))
    sparse_sweep_rows: list[dict] = []
    timing_rows: list[dict] = []

    condition_ids: list[str] = []
    metadata_rows: list[dict] = []
    predictions_by_grid: dict[str, list[np.ndarray]] = {label: [] for label in ("observed", *_MODEL_LABELS)}
    joint_gamma_rows: list[dict] = []
    pair_model_rows: list[dict] = []
    correction_frames: list[pd.DataFrame] = []
    selection_rows: list[dict] = []

    for grid_name, spec in grid_specs.items():
        metadata, grid, samples = parse_grid(responses, spec["regex"])
        if metadata.empty:
            continue
        combo_keys = combination_dose_keys(grid)
        if len(combo_keys) < 2:
            continue

        dose1, marginal1 = single_drug_marginal(grid, axis=0)
        dose2, marginal2 = single_drug_marginal(grid, axis=1)
        # Single-drug sigmoid fit used only to warm-start the joint fit's
        # per-fold nonlinear optimizer below (fit_joint_interaction's
        # init_params1/init_params2) -- not a separate reported model. Timed
        # here and folded into "D-SPIN"'s reported setup cost
        # (dosage_model_timing.csv), since running the joint reproduction as
        # implemented requires this step.
        _joint_setup_start = time.perf_counter()
        params1 = fit_single_drug_sigmoid(dose1, marginal1)
        params2 = fit_single_drug_sigmoid(dose2, marginal2)
        joint_setup_time_seconds = time.perf_counter() - _joint_setup_start

        combo_d1 = np.array([key[0] for key in combo_keys], dtype=float)
        combo_d2 = np.array([key[1] for key in combo_keys], dtype=float)
        observed_combo = np.vstack([grid[key] for key in combo_keys])
        additive_combo = np.vstack(
            [grid[(key[0], 0.0)] + grid[(0.0, key[1])] for key in combo_keys]
        )
        n_combo = len(combo_keys)
        singles, pairs = grid_pair_entities(grid, spec["first_drug"], spec["second_drug"], combo_keys)
        single_variance, pair_variance = grid_pair_variances(variance, samples, spec["first_drug"],
                                                             spec["second_drug"], combo_keys)
        model_inputs = {"single_variance": single_variance, "pair_variance": pair_variance, "precision": precision}
        triples = [(a, b, observed_combo[i]) for i, (a, b) in enumerate(pairs)]
        kernels = dose_entity_kernels(sorted(singles))

        # Joint-fit training set: single-drug marginals (partner at zero, including
        # the shared zero-dose control anchor for both axes) concatenated with *all*
        # combo points -- the full-data version is diagnostics-only, mirroring the
        # per-fold fits below. Reused as the base for the LOCO loop below
        # (each fold appends only the training-fold combo points).
        marg_c1 = np.concatenate([dose1, np.zeros_like(dose2)])
        marg_c2 = np.concatenate([np.zeros_like(dose1), dose2])
        marg_y = np.vstack([marginal1, marginal2])
        joint_params_full = fit_joint_interaction(
            np.concatenate([marg_c1, combo_d1]),
            np.concatenate([marg_c2, combo_d2]),
            np.vstack([marg_y, observed_combo]),
            variant="beta_scaled",
            init_params1=params1,
            init_params2=params2,
        )
        joint_params_unscaled_full = fit_joint_interaction(
            np.concatenate([marg_c1, combo_d1]),
            np.concatenate([marg_c2, combo_d2]),
            np.vstack([marg_y, observed_combo]),
            variant="unscaled",
            init_params1=params1,
            init_params2=params2,
        )
        for program_idx, program in enumerate(program_names):
            joint_gamma_rows.append(
                {
                    "grid": grid_name,
                    "program": program,
                    "gamma_beta_scaled": float(joint_params_full[program_idx, 7]),
                    "gamma_unscaled": float(joint_params_unscaled_full[program_idx, 7]),
                }
            )

        if sparse_training_sizes:
            sparse_sweep_rows.extend(
                sparse_training_sweep_for_grid(
                    grid_name, sparse_training_rng, sparse_training_sizes, sparse_training_repeats,
                    combo_d1, combo_d2, additive_combo, observed_combo,
                    marg_c1, marg_c2, marg_y, params1, params2,
                    singles, pairs, single_variance, pair_variance, precision,
                    out_dir / "dosage_sparse_training_draws.csv",
                    n_jobs=int(getattr(args, "sparse_training_jobs", 1) or 1),
                )
            )

        # Pair model: leave-one-combination-out with and without the dose kernel, and the full fit's parameters.
        _pair_start = time.perf_counter()
        pair_pred, chosen = loco_pair_predictions(singles, triples, entity_kernels=kernels, **model_inputs)
        pair_loco_time_seconds = time.perf_counter() - _pair_start
        pair_plain_pred, _ = loco_pair_predictions(singles, triples, **model_inputs)
        full_fit = fit_pair_model(singles, triples, entity_kernels=kernels, **model_inputs)
        pair_model_rows.append(
            {
                "grid": grid_name,
                **full_fit.hyperparameters(),
                "dose_length_scale": DOSE_LENGTHS[full_fit.kernel_index],
            }
        )
        correction_frames.append(
            pd.DataFrame(
                [full_fit.corrections[e] for e in sorted(full_fit.corrections)],
                index=pd.Index(sorted(full_fit.corrections), name="entity"),
                columns=program_names,
            ).assign(grid=grid_name)
        )

        # Leave-one-combination-out accuracy evaluation. D-SPIN's joint fit
        # refits both sigmoids' shape jointly with gamma on every fold (using
        # the warm-start above), since that's the whole point of testing it.
        joint_pred = np.empty_like(observed_combo)
        joint_unscaled_pred = np.empty_like(observed_combo)
        all_idx = np.arange(n_combo)
        joint_loco_time_seconds = 0.0
        for i in range(n_combo):
            train_idx = all_idx[all_idx != i]
            joint_train_c1 = np.concatenate([marg_c1, combo_d1[train_idx]])
            joint_train_c2 = np.concatenate([marg_c2, combo_d2[train_idx]])
            joint_train_y = np.vstack([marg_y, observed_combo[train_idx]])
            _joint_fold_start = time.perf_counter()
            joint_params_i = fit_joint_interaction(
                joint_train_c1, joint_train_c2, joint_train_y,
                variant="beta_scaled", init_params1=params1, init_params2=params2,
            )
            joint_loco_time_seconds += time.perf_counter() - _joint_fold_start
            joint_unscaled_params_i = fit_joint_interaction(
                joint_train_c1, joint_train_c2, joint_train_y,
                variant="unscaled", init_params1=params1, init_params2=params2,
            )
            joint_pred[i] = evaluate_joint_interaction(
                combo_d1[i:i + 1], combo_d2[i:i + 1], joint_params_i, variant="beta_scaled"
            )[0]
            joint_unscaled_pred[i] = evaluate_joint_interaction(
                combo_d1[i:i + 1], combo_d2[i:i + 1], joint_unscaled_params_i, variant="unscaled"
            )[0]

        for i, (first_dose, second_dose) in enumerate(combo_keys):
            condition_id = (
                f"{grid_name}__{spec['first_drug']}_{dose_label(first_dose)}"
                f"__{spec['second_drug']}_{dose_label(second_dose)}"
            )
            condition_ids.append(condition_id)
            metadata_rows.append(
                {
                    "condition_id": condition_id,
                    "grid": grid_name,
                    "first_drug": spec["first_drug"],
                    "second_drug": spec["second_drug"],
                    "first_dose": first_dose,
                    "second_dose": second_dose,
                    "observed_sample_ids": ";".join(samples[(first_dose, second_dose)]),
                }
            )
            selection_rows.append({"condition_id": condition_id, **chosen[i],
                                   "dose_length_scale": DOSE_LENGTHS[chosen[i]["kernel_index"]]})
        for label, matrix in (
            ("observed", observed_combo),
            ("additive_baseline", additive_combo),
            ("pair_model", pair_pred),
            ("pair_model_no_dose_kernel", pair_plain_pred),
            ("dspin_joint_fit_gamma", joint_pred),
            ("dspin_joint_fit_gamma_unscaled", joint_unscaled_pred),
        ):
            predictions_by_grid[label].append(matrix)

        # Per-model wall-clock timing of exactly the fitting work each reported
        # model needs to run standalone, summed over this grid's n_combo folds.
        # D-SPIN's setup includes the single-drug sigmoid warm-start
        # (joint_setup_time_seconds) since running the joint reproduction as
        # implemented requires it; the pair model has no setup step.
        for model, setup, loco in (
            ("additive_baseline", 0.0, 0.0),
            ("dspin_joint_fit", joint_setup_time_seconds, joint_loco_time_seconds),
            ("pair_model", 0.0, pair_loco_time_seconds),
        ):
            timing_rows.append(
                {
                    "grid": grid_name,
                    "model": model,
                    "n_combo": n_combo,
                    "setup_time_seconds": setup,
                    "loco_time_seconds": loco,
                    "total_time_seconds": setup + loco,
                }
            )

    if not condition_ids:
        searched_pairs = ", ".join(
            f"{spec['first_drug']}/{spec['second_drug']}" for spec in grid_specs.values()
        )
        raise ValueError(
            f"No grid had at least two true dosage-combination points (both doses > 0) "
            f"after searching for drug pairs: {searched_pairs}."
        )

    observed = np.vstack(predictions_by_grid["observed"])
    predictions = {label: np.vstack(predictions_by_grid[label]) for label in _MODEL_LABELS}
    metadata = pd.DataFrame(metadata_rows)
    per_model_metrics = {
        label: metrics_frame(condition_ids, observed, pred, metadata)
        for label, pred in predictions.items()
    }

    metrics = per_model_metrics["additive_baseline"].rename(
        columns={col: f"additive_baseline_{col}" for col in _METRIC_COLUMNS}
    )
    for label in _MODEL_LABELS[1:]:
        subset_cols = [col for col in _METRIC_COLUMNS if col != "observed_norm"]
        subset = per_model_metrics[label][["condition_id", *subset_cols]].rename(
            columns={col: f"{label}_{col}" for col in subset_cols}
        )
        metrics = metrics.merge(subset, on="condition_id", how="left")

    pd.DataFrame(observed, index=condition_ids, columns=program_names).to_csv(out_dir / "observed_response.csv")
    for label, matrix in predictions.items():
        pd.DataFrame(matrix, index=condition_ids, columns=program_names).to_csv(
            out_dir / f"{label}_predicted_response.csv"
        )

    metadata.to_csv(out_dir / "prediction_conditions.csv", index=False)
    metrics.to_csv(out_dir / "prediction_metrics_by_condition.csv", index=False)
    pd.DataFrame(joint_gamma_rows).to_csv(out_dir / "joint_fit_gamma_by_program.csv", index=False)
    pd.DataFrame(pair_model_rows).to_csv(out_dir / "pair_model_parameters.csv", index=False)
    pd.concat(correction_frames).to_csv(out_dir / "pair_model_corrections.csv")
    pd.DataFrame(selection_rows).to_csv(out_dir / "pair_model_selected_hyperparameters.csv", index=False)
    if sparse_sweep_rows:
        pd.DataFrame(sparse_sweep_rows).to_csv(out_dir / "dosage_sparse_training_sweep.csv", index=False)
    pd.DataFrame(timing_rows).to_csv(out_dir / "dosage_model_timing.csv", index=False)
    top_residual_programs(
        condition_ids, program_names, observed, predictions["pair_model"], args.top_n
    ).to_csv(out_dir / "top_prediction_residual_programs.csv", index=False)

    def _summary_rows(group_metadata: pd.DataFrame, group_label: str) -> list[dict]:
        idx = group_metadata.index.to_numpy()
        rows = []
        for label, pred in predictions.items():
            rows.append(
                {
                    "model": label,
                    "group": group_label,
                    **summarize_metric_table(per_model_metrics[label].iloc[idx], observed[idx], pred[idx]),
                }
            )
        return rows

    summary_rows: list[dict] = []
    for grid_name, group in metadata.groupby("grid", observed=False):
        summary_rows += _summary_rows(group, grid_name)
    summary_rows += _summary_rows(metadata, "overall")
    pd.DataFrame(summary_rows).to_csv(out_dir / "prediction_metrics_summary.csv", index=False)

    overall_summary = {
        label: summarize_metric_table(per_model_metrics[label], observed, pred)
        for label, pred in predictions.items()
    }
    summary = {
        "method": args.method_label,
        "responses": args.responses,
        "precision": args.precision,
        "response_variance": args.response_variance,
        "prediction_model": "pair_model_with_dose_kernel_vs_dspin_joint_fit",
        "cv": "leave_one_combination_out",
        "n_conditions": int(len(condition_ids)),
        "n_programs": int(len(program_names)),
        "pair_model_parameters": pair_model_rows,
        **{label: overall_summary[label] for label in _MODEL_LABELS},
    }
    (out_dir / "summary.json").write_text(json.dumps(clean_json(summary), indent=2) + "\n")
    return summary
