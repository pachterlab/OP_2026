"""Descriptor and genetic kernels plus kernel-ridge prediction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ping.metrics import require_finite
from .ridge import fit_kernel_ridge_gcv


def read_drug_descriptors(path: str | Path) -> pd.DataFrame:
    descriptors = pd.read_csv(path, index_col=0)
    descriptors.index = descriptors.index.astype(str)
    descriptors.columns = descriptors.columns.astype(str)
    if descriptors.index.has_duplicates:
        duplicated = descriptors.index[descriptors.index.duplicated()].unique().tolist()
        raise ValueError(f"Drug descriptor matrix has duplicate drug rows: {duplicated[:10]}")
    descriptors = descriptors.apply(pd.to_numeric)
    require_finite(f"drug descriptors {path}", descriptors.to_numpy(dtype=float))
    return descriptors


def parse_name_list(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def descriptor_kernel(x_left: np.ndarray, x_right: np.ndarray, kernel: str) -> np.ndarray:
    x_left = np.asarray(x_left, dtype=np.float64)
    x_right = np.asarray(x_right, dtype=np.float64)
    if x_left.shape[1] != x_right.shape[1]:
        raise ValueError("Descriptor kernel inputs must have the same number of features")
    if kernel == "linear":
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            out = (x_left @ x_right.T) / max(1, x_left.shape[1])
    elif kernel == "cosine":
        left_norm = np.linalg.norm(x_left, axis=1)
        right_norm = np.linalg.norm(x_right, axis=1)
        denom = left_norm[:, None] * right_norm[None, :]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            out = np.divide(x_left @ x_right.T, denom, out=np.zeros_like(denom), where=denom > 0)
    elif kernel == "tanimoto":
        if np.any(x_left < 0) or np.any(x_right < 0):
            raise ValueError("The Tanimoto descriptor kernel requires nonnegative descriptors")
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            dot = x_left @ x_right.T
            left_sq = np.sum(x_left**2, axis=1)
            right_sq = np.sum(x_right**2, axis=1)
            denom = left_sq[:, None] + right_sq[None, :] - dot
            out = np.divide(dot, denom, out=np.zeros_like(dot), where=denom > 0)
    else:
        raise ValueError(f"Unknown descriptor kernel: {kernel}")
    require_finite(f"{kernel} descriptor kernel", out)
    return out


# Up to this many training rows, "cv" scores each centering by exact leave-one-out refits (the left-out row is
# also removed from the train mean and from GCV alpha selection); above it, by the analytic leave-one-out of a
# single GCV fit with the centre held fixed, where one row's effect on the mean is negligible.
EXACT_LOO_MAX_ROWS = 100


def _analytic_loo_from_kernel(
    kernel_train: np.ndarray, y: np.ndarray, alphas: np.ndarray, center: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Analytic leave-one-out predictions of a GCV-selected kernel ridge fit (centre held fixed)."""
    y_fit = y - center
    kernel_train = 0.5 * (kernel_train + kernel_train.T)
    eigenvalues, eigenvectors = np.linalg.eigh(kernel_train)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        uty = eigenvectors.T @ y_fit
    n_rows, n_targets = y.shape
    best_scores = np.full(n_targets, np.inf, dtype=float)
    best_alphas = np.full(n_targets, np.nan, dtype=float)

    for alpha in alphas:
        shrinkage = eigenvalues / (eigenvalues + alpha)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            fitted = eigenvectors @ (shrinkage[:, None] * uty)
        rss = np.sum((y_fit - fitted) ** 2, axis=0)
        denominator = (n_rows - np.sum(shrinkage)) ** 2
        scores = rss / denominator
        update = scores < best_scores
        best_scores[update] = scores[update]
        best_alphas[update] = alpha

    predicted = np.empty_like(y, dtype=float)
    for target_idx, alpha in enumerate(best_alphas):
        weights = 1.0 / (eigenvalues + alpha)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            dual = eigenvectors @ (weights * uty[:, target_idx])
            inverse_diag = np.sum((eigenvectors**2) * weights[None, :], axis=1)
        if np.any(inverse_diag <= 0) or not np.all(np.isfinite(inverse_diag)):
            raise FloatingPointError("kernel ridge inverse diagonal is not positive and finite")
        predicted[:, target_idx] = y[:, target_idx] - dual / inverse_diag
    return predicted, best_alphas


def _fixed_center(y: np.ndarray, mode: str) -> np.ndarray:
    if mode == "train-mean":
        return y.mean(axis=0)
    if mode == "none":
        return np.zeros(y.shape[1], dtype=float)
    raise ValueError(f"Unknown response centering mode: {mode}")


def loo_squared_error(kernel_train: np.ndarray, y: np.ndarray, alphas: np.ndarray, mode: str) -> float:
    """Total leave-one-out squared error of GCV kernel ridge with a fixed centering mode (training rows only)."""
    n_rows = kernel_train.shape[0]
    if n_rows > EXACT_LOO_MAX_ROWS:
        predicted, _ = _analytic_loo_from_kernel(kernel_train, y, alphas, _fixed_center(y, mode))
        return float(np.sum((y - predicted) ** 2))
    total = 0.0
    for i in range(n_rows):
        keep = np.delete(np.arange(n_rows), i)
        center = _fixed_center(y[keep], mode)
        dual, _ = fit_kernel_ridge_gcv(kernel_train[np.ix_(keep, keep)], y[keep] - center, alphas)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            predicted = kernel_train[i, keep] @ dual + center
        total += float(np.sum((y[i] - predicted) ** 2))
    return total


def response_center_vector(
    kernel_train: np.ndarray,
    y_train: np.ndarray,
    alphas: np.ndarray,
    response_center: str,
    details: dict | None = None,
) -> np.ndarray:
    """Centre subtracted before the kernel ridge fit and added back to its predictions.

    "train-mean" / "none" are fixed choices. "cv" picks between them by leave-one-out squared error on the
    training rows alone (never the rows being predicted): an unknown condition far from every training row falls
    back to this centre, so whether that fallback should be the training mean or zero is decided by which one
    predicts held-out training rows better. If ``details`` is given, the chosen mode (and, for "cv", both
    leave-one-out errors) are written into it.
    """
    mode = response_center
    if response_center == "cv":
        if kernel_train.shape[0] < 2:
            raise ValueError("response centering 'cv' needs at least 2 training rows")
        sse = {m: loo_squared_error(kernel_train, y_train, alphas, m) for m in ("train-mean", "none")}
        mode = min(sse, key=sse.get)
        if details is not None:
            details.update(loo_sse_train_mean=sse["train-mean"], loo_sse_none=sse["none"],
                           loo_method="exact" if kernel_train.shape[0] <= EXACT_LOO_MAX_ROWS else "analytic")
    if details is not None:
        details["response_center_chosen"] = mode
    return _fixed_center(y_train, mode)


def kernel_ridge_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    kernel: str,
    alphas: np.ndarray,
    response_center: str,
    details: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    kernel_train = descriptor_kernel(x_train, x_train, kernel)
    center = response_center_vector(kernel_train, y_train, alphas, response_center, details)
    y_fit = y_train - center
    dual, alpha_values = fit_kernel_ridge_gcv(kernel_train, y_fit, alphas)
    kernel_test = descriptor_kernel(x_test, x_train, kernel)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        predicted = kernel_test @ dual + center
    require_finite("descriptor kernel ridge predictions", predicted)
    return predicted, alpha_values, kernel_test


def kernel_ridge_single_lodo_gcv_full(
    x: np.ndarray,
    y: np.ndarray,
    kernel: str,
    alphas: np.ndarray,
    response_center: str,
    details: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Analytic leave-one-out predictions for a GCV-selected kernel ridge fit.

    As with GCV alpha selection in this mode, the centering ("cv") is chosen once on all rows."""
    kernel_train = descriptor_kernel(x, x, kernel)
    center = response_center_vector(kernel_train, y, alphas, response_center, details)
    predicted, best_alphas = _analytic_loo_from_kernel(kernel_train, y, alphas, center)
    require_finite("analytic descriptor kernel ridge leave-one-out predictions", predicted)
    return predicted, best_alphas


def build_genetic_design(
    condition_summary: pd.DataFrame,
    gene_a_col: str = "gene_a",
    gene_b_col: str = "gene_b",
) -> tuple[np.ndarray, list[str], list[tuple[int, ...]]]:
    genes = sorted(
        {
            gene
            for entry in condition_summary[[gene_a_col, gene_b_col]].to_numpy().ravel()
            for gene in [str(entry)]
            if gene and gene.lower() not in {"", "nan", "none", "ctrl"}
        }
    )
    gene_to_idx = {gene: idx for idx, gene in enumerate(genes)}
    design = np.zeros((len(condition_summary), len(genes)), dtype=float)
    gene_sets: list[tuple[int, ...]] = []
    for row_idx, row in condition_summary.iterrows():
        row_genes = tuple(
            gene_to_idx[g]
            for g in (str(row[gene_a_col]), str(row[gene_b_col]))
            if g and g in gene_to_idx
        )
        gene_sets.append(row_genes)
        for gene_idx in row_genes:
            design[row_idx, gene_idx] = 1.0
    return design, genes, gene_sets


def build_gene_kernel_from_go(go_path: str | Path, genes: list[str]) -> np.ndarray:
    gene_to_idx = {gene: idx for idx, gene in enumerate(genes)}
    go = pd.read_csv(go_path, usecols=["source", "target", "importance"])
    go = go.loc[go["source"].isin(gene_to_idx)]
    targets = sorted(set(go["target"].astype(str)) | set(genes))
    target_to_idx = {gene: idx for idx, gene in enumerate(targets)}
    descriptor = np.zeros((len(genes), len(targets)), dtype=np.float32)
    for row in go.itertuples(index=False):
        descriptor[gene_to_idx[str(row.source)], target_to_idx[str(row.target)]] = float(row.importance)
    for gene, idx in gene_to_idx.items():
        descriptor[idx, target_to_idx[gene]] = max(descriptor[idx, target_to_idx[gene]], 1.0)
    norms = np.linalg.norm(descriptor, axis=1)
    norms = np.maximum(norms, np.finfo(np.float32).eps)
    descriptor = descriptor / norms.reshape(-1, 1)
    kernel = descriptor @ descriptor.T
    kernel = 0.5 * (kernel + kernel.T)
    np.fill_diagonal(kernel, 1.0)
    return kernel.astype(np.float64, copy=False)


def fit_entity_kernel_ridge_extrapolation(
    entity_names: list[str],
    entity_kernel: np.ndarray,
    known_effects: dict[str, np.ndarray],
    alphas: np.ndarray,
) -> dict[str, np.ndarray]:
    """Stage 1 of the two-stage unseen-entity model: kernel-ridge
    extrapolation of every entity's own effect (known or unseen) from known
    entities' own observed effects, via a precomputed entity-similarity
    kernel. Domain-agnostic -- `entity_kernel` may be a GO-derived gene
    kernel or a precomputed drug descriptor kernel; this function only
    operates on the Gram matrix and named effects. Mirrors
    kernel_ridge_predict's own math (kernel-ridge GCV fit on known x known,
    predict via known x all, no response centring), generalized to accept an
    already-built kernel matrix instead of recomputing one from raw feature
    vectors -- necessary for a GO-derived kernel, which has no underlying
    feature vector. Known entities get their fitted (shrunk) value, not
    their observed effect."""
    name_to_idx = {name: i for i, name in enumerate(entity_names)}
    known_names = [n for n in entity_names if n in known_effects]
    known_idx = np.array([name_to_idx[n] for n in known_names])
    y_known = np.vstack([known_effects[n] for n in known_names])
    dual, _alphas = fit_kernel_ridge_gcv(entity_kernel[np.ix_(known_idx, known_idx)], y_known, alphas)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        predicted_all = entity_kernel[:, known_idx] @ dual
    require_finite("entity kernel-ridge extrapolation", predicted_all)
    return {name: predicted_all[i] for i, name in enumerate(entity_names)}
