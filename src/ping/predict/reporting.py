"""Metric computation, bootstrap/permutation stats, and response output writing."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from ping.metrics import (
    cosine,
    global_r2,
    relative_residual_norm,
    require_finite,
    vector_r2,
)


def read_matrix(path: str | Path) -> pd.DataFrame:
    matrix = pd.read_csv(path, index_col=0)
    matrix.index = matrix.index.astype(str)
    matrix.columns = matrix.columns.astype(str)
    matrix = matrix.apply(pd.to_numeric)
    require_finite(f"matrix {path}", matrix.to_numpy(dtype=float))
    return matrix


def read_precision(path: str | Path | None, columns: list[str]) -> np.ndarray:
    """A program-by-program precision CSV (ping-fit's precision.csv) reordered to ``columns`` (the response
    columns it is the metric of)."""
    if path is None:
        raise ValueError("--precision is required: the pair model and the moment scale are fit in its metric")
    precision = read_matrix(path)
    missing = sorted(set(columns) - set(precision.index) | set(columns) - set(precision.columns))
    if missing:
        raise ValueError(f"precision {path} lacks response columns {missing[:5]}")
    return precision.loc[columns, columns].to_numpy(dtype=float)


def bootstrap_metric_ci(
    observed: np.ndarray,
    predicted: np.ndarray,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    rng: np.random.Generator | None = None,
) -> dict[str, float | int]:
    """Percentile bootstrap CIs for global_r2, mean_cosine, and mean_relative_residual_norm.

    Resamples conditions (rows) with replacement.  The per-bootstrap row
    indices are drawn one at a time (matching the RNG draw sequence of a
    naive per-iteration implementation exactly), but the O(n_genes) metric
    arithmetic for all `n_bootstrap` resamples is batched into a handful of
    array operations instead of a Python loop: a naive loop recomputing
    einsum/norm over the full (n, n_genes) response matrices on every
    iteration dominates runtime once n_genes is in the thousands, even though
    the underlying statistics only need O(n) per-row scalars (already
    finalized before resampling) plus one (n_bootstrap, n) x (n, n_genes)
    matmul for the R^2 denominator's resampled column means.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    n = len(observed)
    obs_norms = np.linalg.norm(observed, axis=1)
    obs_sq_norms = obs_norms**2
    pred_norms = np.linalg.norm(predicted, axis=1)
    row_sqerr = np.sum((observed - predicted) ** 2, axis=1)
    dots = np.einsum("ij,ij->i", observed, predicted)
    denom_row = obs_norms * pred_norms
    row_cosine = np.where(denom_row > 0, dots / np.maximum(denom_row, np.finfo(float).eps), np.nan)
    row_rrn = np.where(obs_norms > 0, np.sqrt(row_sqerr) / np.maximum(obs_norms, np.finfo(float).eps), np.nan)

    idx = np.empty((n_bootstrap, n), dtype=np.intp)
    for b in range(n_bootstrap):
        idx[b] = rng.integers(0, n, size=n)

    # Row-scalar quantities (SS_res, cosine, RRN) are cheap direct gathers
    # regardless of n_genes, since they're already reduced to one number per
    # original condition.
    ss_res = row_sqerr[idx].sum(axis=1)
    a_term = obs_sq_norms[idx].sum(axis=1)
    with np.errstate(invalid="ignore"):
        mean_cosines = np.nanmean(row_cosine[idx], axis=1)
        mean_rrns = np.nanmean(row_rrn[idx], axis=1)

    # global_r2's denominator uses the resampled matrix's own per-gene column
    # means, so it needs the (n_genes,)-length column sum per bootstrap.
    # Computed via one resample-count matrix times `observed`, rather than
    # materializing an (n_bootstrap, n, n_genes) gathered array.
    counts = np.zeros((n_bootstrap, n))
    np.add.at(counts, (np.repeat(np.arange(n_bootstrap), n), idx.ravel()), 1.0)
    col_sums = counts @ observed
    denom = a_term - np.sum(col_sums**2, axis=1) / n
    with np.errstate(invalid="ignore", divide="ignore"):
        r2s = np.where(denom == 0, np.nan, 1.0 - ss_res / denom)
    lo_pct = (1.0 - ci) / 2.0 * 100.0
    hi_pct = (1.0 - lo_pct / 100.0) * 100.0
    out: dict[str, float | int] = {"bootstrap_n": n_bootstrap, "bootstrap_ci": ci}
    for name, vals in [
        ("global_r2", r2s),
        ("mean_cosine", mean_cosines),
        ("mean_relative_residual_norm", mean_rrns),
    ]:
        finite = vals[np.isfinite(vals)]
        if len(finite) > 0:
            out[f"{name}_ci_lower"] = float(np.percentile(finite, lo_pct))
            out[f"{name}_ci_upper"] = float(np.percentile(finite, hi_pct))
        else:
            out[f"{name}_ci_lower"] = float("nan")
            out[f"{name}_ci_upper"] = float("nan")
    return out


def permutation_pvalue(
    observed: np.ndarray,
    predicted: np.ndarray,
    n_permutations: int = 10000,
    rng: np.random.Generator | None = None,
) -> dict[str, float | int]:
    """One-sided permutation p-values for global_r2 and mean_cosine.

    Permutes which predicted vector is matched to each observed vector, testing
    whether the real pairing is better than random.  Permutations are still
    drawn one at a time (matching the RNG draw sequence of a naive
    per-iteration implementation exactly), but the O(n_genes) arithmetic per
    permutation is replaced by gathers against a precomputed n x n
    observed/predicted dot-product matrix: a naive loop recomputing
    einsum/norm over the full (n, n_genes) matrices on every permutation
    dominates runtime once n_genes is in the thousands, even though only the
    observed<->predicted pairing (not the underlying gene-level data) changes
    between permutations.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    n = len(observed)
    obs_norms = np.linalg.norm(observed, axis=1)
    pred_norms = np.linalg.norm(predicted, axis=1)
    # real metrics
    real_r2 = global_r2(observed, predicted)
    dots_real = np.einsum("ij,ij->i", observed, predicted)
    denom_real = obs_norms * pred_norms
    cosines_real = np.where(denom_real > 0, dots_real / np.maximum(denom_real, np.finfo(float).eps), np.nan)
    real_mean_cosine = float(np.nanmean(cosines_real))

    # null distribution via permutation: observed is never permuted, so its
    # own R^2 denominator and both sides' total squared norms are
    # permutation-invariant and computed once, outside the loop.
    ss_tot = float(np.sum((observed - observed.mean(axis=0, keepdims=True)) ** 2))
    total_obs_sq = float(np.sum(obs_norms**2))
    total_pred_sq = float(np.sum(pred_norms**2))
    dot_matrix = observed @ predicted.T  # dot_matrix[i, k] = dot(observed[i], predicted[k])

    perms = np.empty((n_permutations, n), dtype=np.intp)
    for b in range(n_permutations):
        perms[b] = rng.permutation(n)

    rows = np.arange(n)
    gathered_dots = dot_matrix[rows, perms]  # (n_permutations, n): dot(observed[i], predicted[perms[b, i]])
    sum_dots = gathered_dots.sum(axis=1)
    ss_res = total_obs_sq + total_pred_sq - 2.0 * sum_dots
    null_r2 = np.full(n_permutations, np.nan) if ss_tot == 0 else 1.0 - ss_res / ss_tot

    pred_norms_perm = pred_norms[perms]
    denom_perm = obs_norms[None, :] * pred_norms_perm
    with np.errstate(invalid="ignore"):
        cos_vals = np.where(denom_perm > 0, gathered_dots / np.maximum(denom_perm, np.finfo(float).eps), np.nan)
        null_cosine = np.nanmean(cos_vals, axis=1)
    finite_r2 = null_r2[np.isfinite(null_r2)]
    finite_cos = null_cosine[np.isfinite(null_cosine)]
    pval_r2 = (
        float(np.mean(finite_r2 >= real_r2))
        if len(finite_r2) > 0 and np.isfinite(real_r2) else float("nan")
    )
    pval_cos = (
        float(np.mean(finite_cos >= real_mean_cosine))
        if len(finite_cos) > 0 and np.isfinite(real_mean_cosine) else float("nan")
    )
    return {
        "permutation_pvalue_global_r2": pval_r2,
        "permutation_pvalue_mean_cosine": pval_cos,
        "n_permutations": n_permutations,
    }


def metrics_frame(
    condition_ids: list[str],
    observed: np.ndarray,
    predicted: np.ndarray,
    extra_columns: pd.DataFrame | None = None,
) -> pd.DataFrame:
    rows = []
    residual = observed - predicted
    for idx, condition_id in enumerate(condition_ids):
        rows.append(
            {
                "condition_id": condition_id,
                "observed_norm": float(np.linalg.norm(observed[idx])),
                "predicted_norm": float(np.linalg.norm(predicted[idx])),
                "residual_norm": float(np.linalg.norm(residual[idx])),
                "cosine_observed_predicted": cosine(observed[idx], predicted[idx]),
                "rmse": float(np.sqrt(np.mean(residual[idx] ** 2))),
                "relative_residual_norm": relative_residual_norm(observed[idx], predicted[idx]),
                "r2_over_programs": vector_r2(observed[idx], predicted[idx]),
            }
        )
    metrics = pd.DataFrame(rows)
    if extra_columns is not None:
        metrics = metrics.merge(extra_columns, on="condition_id", how="left")
    return metrics


def summarize_metric_table(
    metrics: pd.DataFrame,
    observed: np.ndarray,
    predicted: np.ndarray,
    n_bootstrap: int = 1000,
    n_permutations: int = 10000,
    rng: np.random.Generator | None = None,
) -> dict[str, float | int]:
    result: dict[str, float | int] = {
        "n_conditions": int(len(metrics)),
        "mean_cosine": float(metrics["cosine_observed_predicted"].mean()),
        "median_cosine": float(metrics["cosine_observed_predicted"].median()),
        "min_cosine": float(metrics["cosine_observed_predicted"].min()),
        "mean_rmse": float(metrics["rmse"].mean()),
        "median_rmse": float(metrics["rmse"].median()),
        "mean_relative_residual_norm": float(metrics["relative_residual_norm"].mean()),
        "median_relative_residual_norm": float(metrics["relative_residual_norm"].median()),
        # RRMSE (relative RMSE): RMSE_pooled / RMS(observed),
        # i.e. ||obs_stack - pred_stack|| / ||obs_stack|| over the whole
        # stacked eval matrix -- algebraically identical to dividing the
        # pooled RMSE by the RMS of the observed values (the RMS(obs)/mean(obs)
        # normalization ambiguity in the literature's "RRMSE" name is
        # resolved here in favor of RMS(obs): our response deltas are
        # signed and roughly zero-centered across programs/conditions, so
        # mean(obs) can sit near zero or flip sign, making that normalization
        # unstable/undefined for this kind of data -- RMS(obs) has no such
        # failure mode. Distinct from mean_relative_residual_norm's simple
        # average of per-condition ratios (each condition normalized by its
        # OWN norm, so a weak-effect condition can inflate to a huge ratio
        # from a small absolute error, distorting the mean by exactly as
        # much as a strong-effect condition regardless of how little real
        # signal it contributes) and from RMSRE (root mean square relative
        # error, sqrt(mean((resid_i/obs_i)^2)), which normalizes PER ENTRY
        # before aggregating and so amplifies near-zero entries rather than
        # downweighting them -- the wrong direction for this project's
        # goal). RRMSE instead weights every (condition, program) cell by
        # its own squared magnitude in one pooled ratio, so a near-null
        # cell -- whether a weak program within a condition or an entire
        # weak-effect condition -- can only ever contribute a small amount;
        # equivalent to sqrt(1 - global_r2 computed against a zero
        # baseline), not the colmean-baseline global_r2 below.
        "rrmse": relative_residual_norm(observed, predicted),
        "global_r2": global_r2(observed, predicted),
    }
    if n_bootstrap > 0:
        result.update(bootstrap_metric_ci(observed, predicted, n_bootstrap=n_bootstrap, rng=rng))
    if n_permutations > 0:
        result.update(permutation_pvalue(observed, predicted, n_permutations=n_permutations, rng=rng))
    return result


def apply_canonical_observed(
    canonical_observed_path: str | Path | None,
    condition_ids: list[str],
    program_names: list[str],
    observed: np.ndarray,
) -> np.ndarray:
    """Override an independently-computed ``observed`` with a shared
    ``benchmarks/helpers/canonical_observed.py`` output CSV, if given.

    A script's own independently-derived observed response can disagree
    with the cross-method canonical ground truth (a different random
    matched-control draw, a different program basis), so every method of a
    task is scored against the one canonical file.
    Falls back to the given ``observed`` (with a loud warning) if
    ``canonical_observed_path`` is falsy, for datasets/tasks that don't
    have a canonical file yet.
    """
    if not canonical_observed_path:
        warnings.warn(
            "No canonical-observed path given: using this script's own "
            "independently-derived observed_response.csv, which can disagree "
            "with the cross-method canonical ground truth. Pass a "
            "canonical-observed file for a trustworthy result.",
            stacklevel=2,
        )
        return observed

    canon = pd.read_csv(canonical_observed_path, index_col=0)
    missing = set(condition_ids) - set(canon.index.astype(str))
    if missing:
        raise ValueError(
            f"canonical-observed file {str(canonical_observed_path)!r} is missing "
            f"{len(missing)} of this run's held-out conditions, e.g. {sorted(missing)[:5]}"
        )
    canon_aligned = canon.loc[condition_ids]
    if list(canon_aligned.columns) != list(program_names):
        raise ValueError(
            f"canonical-observed program columns don't match this run's "
            f"program_names (got {list(canon_aligned.columns)[:3]}..., "
            f"expected {list(program_names)[:3]}...)"
        )
    return canon_aligned.to_numpy(dtype=float)


def write_response_outputs(
    out_dir: Path,
    condition_ids: list[str],
    program_names: list[str],
    observed: np.ndarray,
    predicted: np.ndarray,
) -> None:
    residual = observed - predicted
    pd.DataFrame(observed, index=condition_ids, columns=program_names).to_csv(out_dir / "observed_response.csv")
    pd.DataFrame(predicted, index=condition_ids, columns=program_names).to_csv(out_dir / "predicted_response.csv")
    pd.DataFrame(residual, index=condition_ids, columns=program_names).to_csv(out_dir / "prediction_residual_response.csv")


def top_residual_programs(
    condition_ids: list[str],
    program_names: list[str],
    observed: np.ndarray,
    predicted: np.ndarray,
    top_n: int,
) -> pd.DataFrame:
    rows = []
    residual = observed - predicted
    for row_idx, condition_id in enumerate(condition_ids):
        order = np.argsort(np.abs(residual[row_idx]))[::-1][:top_n]
        for rank, program_idx in enumerate(order, start=1):
            rows.append(
                {
                    "condition_id": condition_id,
                    "rank": rank,
                    "program": program_names[program_idx],
                    "observed": float(observed[row_idx, program_idx]),
                    "predicted": float(predicted[row_idx, program_idx]),
                    "residual": float(residual[row_idx, program_idx]),
                    "abs_residual": float(abs(residual[row_idx, program_idx])),
                }
            )
    return pd.DataFrame(rows)


def top_abs_programs(
    condition_ids: list[str],
    program_names: list[str],
    values: np.ndarray,
    top_n: int,
    value_name: str,
) -> pd.DataFrame:
    rows = []
    for row_idx, condition_id in enumerate(condition_ids):
        order = np.argsort(np.abs(values[row_idx]))[::-1][:top_n]
        for rank, program_idx in enumerate(order, start=1):
            value = float(values[row_idx, program_idx])
            rows.append(
                {
                    "condition_id": condition_id,
                    "rank": rank,
                    "program": program_names[program_idx],
                    value_name: value,
                    f"abs_{value_name}": abs(value),
                }
            )
    return pd.DataFrame(rows)
