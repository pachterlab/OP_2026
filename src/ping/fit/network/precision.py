"""Precision/covariance estimation, partial correlations, and relative-effect (EB) estimation."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ping.shrinkage import normal_normal_shrinkage


def estimate_precision(
    samples: np.ndarray,
    shrinkage: str,
    ridge: float,
    glasso_cv_folds: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | str]]:
    if samples.shape[0] < 2:
        raise ValueError("at least two cells are required to estimate covariance")

    details: dict[str, float | str] = {"method": shrinkage, "n_samples": int(samples.shape[0])}
    if shrinkage == "graphical-lasso-cv":
        try:
            from sklearn.covariance import GraphicalLassoCV, LedoitWolf
            from sklearn.exceptions import ConvergenceWarning
        except ImportError as exc:
            raise RuntimeError("--shrinkage graphical-lasso-cv requires scikit-learn") from exc
        cv_folds = min(glasso_cv_folds, samples.shape[0])
        if cv_folds < 2:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                estimator = LedoitWolf().fit(samples)
            covariance = estimator.covariance_
            precision = stable_inverse(add_ridge(covariance, ridge)[0])
            details["fallback"] = "ledoit-wolf"
            details["ledoit_wolf_shrinkage"] = float(estimator.shrinkage_)
            return covariance, precision, details
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                warnings.simplefilter("ignore", ConvergenceWarning)
                # Serial: the folds' graphical-lasso paths are small (programs x programs) Python-level loops, so
                # process workers cost more in start-up and data transfer than they save (identical result,
                # ~2.3x faster than n_jobs=-1 on a 48-core box for 30 programs x 100k cells).
                estimator = GraphicalLassoCV(cv=cv_folds, n_jobs=1).fit(samples)
            covariance = estimator.covariance_
            precision = estimator.precision_
            details["graphical_lasso_alpha"] = float(estimator.alpha_)
            details["graphical_lasso_cv_folds"] = int(cv_folds)
            return covariance, precision, details
        except Exception as exc:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                estimator = LedoitWolf().fit(samples)
            covariance = estimator.covariance_
            covariance, ridge_details = add_ridge(covariance, ridge)
            precision = stable_inverse(covariance)
            details["fallback"] = "ledoit-wolf"
            details["fallback_reason"] = str(exc)
            details["ledoit_wolf_shrinkage"] = float(estimator.shrinkage_)
            details.update(ridge_details)
            return covariance, precision, details
    if shrinkage == "ledoit-wolf":
        try:
            from sklearn.covariance import LedoitWolf
        except ImportError as exc:
            raise RuntimeError("--shrinkage ledoit-wolf requires scikit-learn") from exc
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            estimator = LedoitWolf().fit(samples)
        covariance = estimator.covariance_
        details["ledoit_wolf_shrinkage"] = float(estimator.shrinkage_)
    elif shrinkage == "oas":
        try:
            from sklearn.covariance import OAS
        except ImportError as exc:
            raise RuntimeError("--shrinkage oas requires scikit-learn") from exc
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            estimator = OAS().fit(samples)
        covariance = estimator.covariance_
        details["oas_shrinkage"] = float(estimator.shrinkage_)
    else:
        centered = samples - samples.mean(axis=0, keepdims=True)
        denom = max(centered.shape[0] - 1, 1)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            covariance = centered.T @ centered / denom
        if not np.all(np.isfinite(covariance)):
            raise FloatingPointError("non-finite empirical covariance estimate")

    if shrinkage == "ridge" or ridge > 0:
        covariance, ridge_details = add_ridge(covariance, ridge)
        details.update(ridge_details)
    precision = stable_inverse(covariance)
    return covariance, precision, details


def cell_residual_precision(
    samples: np.ndarray,
    condition_labels: np.ndarray,
    ridge: float = 1e-6,
    glasso_cv_folds: int = 5,
) -> tuple[np.ndarray, dict[str, float | str]]:
    """The pooled Gaussian model's precision Omega, as ``ping-fit --network-data cell-residuals`` estimates it:
    cross-validated graphical lasso on the within-condition cell residuals (each cell minus its condition mean),
    rows in input order. ``samples`` is cells x features in the coordinates the caller models responses in."""
    samples = np.asarray(samples, dtype=np.float64)
    _, inverse = np.unique(np.asarray(condition_labels).astype(str), return_inverse=True)
    means = np.zeros((inverse.max() + 1, samples.shape[1]))
    np.add.at(means, inverse, samples)
    means /= np.bincount(inverse)[:, None]
    _, precision, details = estimate_precision(samples - means[inverse], "graphical-lasso-cv", ridge, glasso_cv_folds)
    details["network_data"] = "cell-residuals"
    return precision, details


def graphical_lasso_precision(samples: np.ndarray, alpha: float, max_iter: int = 500) -> np.ndarray:
    """Precision matrix from a fixed-penalty graphical lasso.

    Unlike ``estimate_precision``'s ``graphical-lasso-cv`` mode this uses a caller-
    supplied ``alpha`` rather than cross-validating it, which is what the precision
    sensitivity sweeps need. Falls back to a lightly ridged Ledoit-Wolf inverse when
    the graphical lasso fails to converge.
    """
    from sklearn.covariance import GraphicalLasso, LedoitWolf

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return GraphicalLasso(alpha=alpha, max_iter=max_iter).fit(samples).precision_
        except Exception:
            lw = LedoitWolf().fit(samples)
            cov = lw.covariance_
            ridge = 1e-6 * float(np.median(np.diag(cov)))
            return np.linalg.inv(cov + np.eye(cov.shape[0]) * ridge)


def add_ridge(covariance: np.ndarray, ridge: float) -> tuple[np.ndarray, dict[str, float]]:
    diag_scale = float(np.median(np.diag(covariance)))
    if not np.isfinite(diag_scale) or diag_scale <= 0:
        diag_scale = 1.0
    return (
        covariance + np.eye(covariance.shape[0]) * ridge * diag_scale,
        {"ridge": float(ridge), "ridge_scale": diag_scale},
    )


def batch_control_rows(
    x: np.ndarray,
    condition_index: np.ndarray,
    cell_batch: np.ndarray,
    control_rows: list[int],
    means: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[object, list[int]]]:
    """The rows to average as each batch's control reference, from the controls' own cells.

    A control condition whose cells all lie in one batch contributes its condition mean (its row of ``means``). One
    that spans several batches contributes, to each of those batches, the mean of its cells in that batch; these
    means are appended to ``means`` as extra rows. Returns (means with the extra rows, cells behind every row,
    {batch: rows to average}).
    """
    cell_batch = np.asarray(cell_batch, dtype=object)
    n_cells = [int(np.sum(condition_index == idx)) for idx in range(means.shape[0])]
    extra: list[np.ndarray] = []
    rows_by_batch: dict[object, list[int]] = {}
    for row in control_rows:
        in_condition = condition_index == row
        batches = pd.unique(cell_batch[in_condition])
        if len(batches) == 1:
            rows_by_batch.setdefault(batches[0], []).append(row)
            continue
        for batch in batches:
            cells = in_condition & (cell_batch == batch)
            rows_by_batch.setdefault(batch, []).append(means.shape[0] + len(extra))
            extra.append(x[cells].mean(axis=0))
            n_cells.append(int(cells.sum()))
    extended = np.vstack([means, *extra]) if extra else means
    return extended, np.asarray(n_cells, dtype=float), rows_by_batch


def _rows_by_batch(control_rows: list[int], condition_batch: np.ndarray) -> dict[object, list[int]]:
    """Each control condition counted in its own batch: right whenever no control condition spans batches."""
    rows: dict[object, list[int]] = {}
    for row in control_rows:
        rows.setdefault(condition_batch[row], []).append(row)
    return rows


def control_relative_rows(
    matrix: np.ndarray,
    control_rows: list[int],
    condition_batch: np.ndarray | None,
    rows_by_batch: dict[object, list[int]] | None = None,
) -> tuple[np.ndarray, str]:
    """Each condition minus its control reference: the equal-weight average of the control rows of its batch
    (``rows_by_batch``, from ``batch_control_rows``; by default each control condition counts in its own batch), or of
    all control conditions when there are no batches or its batch has no controls. ``matrix`` may carry the extra
    rows ``batch_control_rows`` appends; one row per condition is returned."""
    if condition_batch is None:
        control_mean = matrix[control_rows].mean(axis=0)
        return matrix - control_mean, "global_control_average"

    if rows_by_batch is None:
        rows_by_batch = _rows_by_batch(control_rows, condition_batch)
    relative = np.zeros_like(matrix[: len(condition_batch)])
    global_control_mean = matrix[control_rows].mean(axis=0)
    for idx, batch in enumerate(condition_batch):
        batch_control_rows = rows_by_batch.get(batch, [])
        if batch_control_rows:
            control_mean = matrix[batch_control_rows].mean(axis=0)
        else:
            control_mean = global_control_mean
        relative[idx] = matrix[idx] - control_mean
    return relative, "batch_matched_control_average"


def control_reference_sampling_factors(
    matrix: np.ndarray,
    control_rows: list[int],
    condition_batch: np.ndarray | None,
    n_cells_by_condition: np.ndarray,
    rows_by_batch: dict[object, list[int]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Each condition's control reference and its sampling factor sum_k w_k^2 / n_k over the control rows averaged
    (same rows and arguments as ``control_relative_rows``; ``n_cells_by_condition`` covers every row of ``matrix``)."""
    if not control_rows:
        raise ValueError("at least one control row is required")

    def reference(rows: list[int]) -> tuple[np.ndarray, float]:
        weights = np.full(len(rows), 1.0 / len(rows), dtype=float)
        ref = matrix[rows].mean(axis=0)
        ns = np.maximum(n_cells_by_condition[rows].astype(float), 1.0)
        factor = float(np.sum((weights**2) / ns))
        return ref, factor

    n_conditions = matrix.shape[0] if condition_batch is None else len(condition_batch)
    references = np.zeros_like(matrix[:n_conditions])
    factors = np.zeros(n_conditions, dtype=float)
    global_reference, global_factor = reference(control_rows)
    if condition_batch is None:
        references[:, :] = global_reference
        factors[:] = global_factor
        return references, factors

    if rows_by_batch is None:
        rows_by_batch = _rows_by_batch(control_rows, condition_batch)
    for idx, batch in enumerate(condition_batch):
        batch_control_rows = rows_by_batch.get(batch, [])
        if batch_control_rows:
            ref, factor = reference(batch_control_rows)
        else:
            ref, factor = global_reference, global_factor
        references[idx] = ref
        factors[idx] = factor
    return references, factors


def normal_normal_eb_relative_effects(
    x: np.ndarray,
    means: np.ndarray,
    relative_means: np.ndarray,
    condition_index: np.ndarray,
    control_rows: list[int],
    condition_batch: np.ndarray | None,
    control_reference: tuple[np.ndarray, np.ndarray, dict[object, list[int]]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, float | int | str]]:
    """Normal-normal shrinkage of the control-relative condition effects. ``control_reference`` is
    ``batch_control_rows``'s output when the controls' cells were matched by batch."""
    n_conditions = means.shape[0]
    n_cells_by_condition = np.array(
        [np.sum(condition_index == idx) for idx in range(n_conditions)],
        dtype=float,
    )
    fitted_means = means[condition_index]
    residuals = x - fitted_means
    denom = max(int(x.shape[0] - n_conditions), 1)
    pooled_var = np.sum(residuals * residuals, axis=0) / denom
    pooled_var = np.maximum(pooled_var, np.finfo(float).eps)

    if control_reference is None:
        _, reference_factors = control_reference_sampling_factors(
            means, control_rows, condition_batch, n_cells_by_condition)
    else:
        reference_means, reference_cells, rows_by_batch = control_reference
        _, reference_factors = control_reference_sampling_factors(
            reference_means, control_rows, condition_batch, reference_cells, rows_by_batch)
    sampling_var = pooled_var.reshape(1, -1) * (
        (1.0 / np.maximum(n_cells_by_condition, 1.0)).reshape(-1, 1)
        + reference_factors.reshape(-1, 1)
    )

    control_row_set = set(control_rows)
    effect_rows = np.array(
        [idx for idx in range(n_conditions) if idx not in control_row_set],
        dtype=int,
    )
    if effect_rows.size < 2:
        effect_rows = np.arange(n_conditions, dtype=int)

    shrunk, weights, _ = normal_normal_shrinkage(relative_means, sampling_var, prior_rows=effect_rows)
    # Posterior variance: Var[μ|x̄] = w_c * σ²_noise/n_c = weights * sampling_var
    posterior_var = weights * sampling_var
    details: dict[str, float | int | str] = {
        "method": "normal_normal_empirical_bayes",
        "prior": "zero_centered_programwise_normal",
        "sampling_variance": "pooled_within_condition_program_variance",
        "n_effect_rows": int(effect_rows.size),
        "mean_shrinkage_weight": float(np.mean(weights)),
        "median_shrinkage_weight": float(np.median(weights)),
        "min_shrinkage_weight": float(np.min(weights)),
        "max_shrinkage_weight": float(np.max(weights)),
        "mean_posterior_sd": float(np.mean(np.sqrt(posterior_var))),
    }
    return shrunk, weights, posterior_var, sampling_var, details


def symmetric_psd_square_root(matrix: np.ndarray) -> np.ndarray:
    symmetric = 0.5 * (matrix + matrix.T)
    values, vectors = np.linalg.eigh(symmetric)
    values = np.clip(values, 0.0, None)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        root = (vectors * np.sqrt(values).reshape(1, -1)) @ vectors.T
    if not np.all(np.isfinite(root)):
        raise FloatingPointError("non-finite precision square-root matrix")
    return root


def stable_inverse(matrix: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.linalg.pinv(matrix, hermitian=True)


def partial_correlation(precision: np.ndarray) -> np.ndarray:
    diag = np.diag(precision)
    if np.any(diag <= 0) or np.any(~np.isfinite(diag)):
        raise ValueError("precision matrix has non-positive diagonal entries")
    scale = np.sqrt(np.outer(diag, diag))
    partial = -precision / scale
    np.fill_diagonal(partial, 0.0)
    return partial
