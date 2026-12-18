"""Kernel-ridge fitting with generalized cross-validation."""

from __future__ import annotations

import numpy as np

from ping.metrics import require_finite

# Kernel-ridge penalties tried by generalized cross-validation: 1 and 3 times each power of ten from 1e-6 to
# 1e4. Every task (new-drug descriptors, GO-kernel extrapolation of unseen genes) uses this one grid.
DEFAULT_ALPHAS = ("1e-6,3e-6,1e-5,3e-5,1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,1e-1,3e-1,1,3,10,30,100,300,1000,3000,10000")


def parse_alphas(value: str) -> np.ndarray:
    alphas = np.array([float(part) for part in value.split(",") if part.strip()], dtype=float)
    if alphas.size == 0 or np.any(alphas <= 0) or not np.all(np.isfinite(alphas)):
        raise ValueError("--alphas must contain finite positive values")
    return alphas


def fit_kernel_ridge_gcv(kernel_train: np.ndarray, y: np.ndarray, alphas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Kernel ridge with response-specific alpha selected by generalized cross-validation."""
    kernel_train = 0.5 * (kernel_train + kernel_train.T)
    eigenvalues, eigenvectors = np.linalg.eigh(kernel_train)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        uty = eigenvectors.T @ y
    n_rows = kernel_train.shape[0]
    n_targets = y.shape[1]
    best_scores = np.full(n_targets, np.inf, dtype=float)
    best_alphas = np.full(n_targets, np.nan, dtype=float)

    for alpha in alphas:
        shrinkage = eigenvalues / (eigenvalues + alpha)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            fitted = eigenvectors @ (shrinkage[:, None] * uty)
        rss = np.sum((y - fitted) ** 2, axis=0)
        denominator = (n_rows - np.sum(shrinkage)) ** 2
        scores = rss / denominator
        update = scores < best_scores
        best_scores[update] = scores[update]
        best_alphas[update] = alpha

    dual_coefficients = np.empty((kernel_train.shape[0], n_targets), dtype=float)
    for target_idx, alpha in enumerate(best_alphas):
        weights = 1.0 / (eigenvalues + alpha)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            dual_coefficients[:, target_idx] = eigenvectors @ (weights * uty[:, target_idx])

    require_finite("kernel ridge dual coefficients", dual_coefficients)
    return dual_coefficients, best_alphas
