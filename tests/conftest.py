"""Shared fixtures for PING tests.

The `gaussian_model` fixture provides a small synthetic perturbation dataset
sampled from the PING generative model so tests have realistic inputs without
hitting disk or running the full pipeline.
"""

from __future__ import annotations

import numpy as np
import pytest


def _build_precision(n_programs: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Return a sparse, positive-definite precision matrix and its inverse."""
    edges = [(0, 1, 0.30), (1, 2, -0.25), (2, 3, 0.28), (3, 4, -0.22), (0, 4, 0.18)]
    precision = np.eye(n_programs)
    for i, j, w in edges:
        if i < n_programs and j < n_programs:
            precision[i, j] = -w
            precision[j, i] = -w
    min_eig = float(np.linalg.eigvalsh(precision).min())
    if min_eig <= 0.05:
        precision += np.eye(n_programs) * (0.05 - min_eig)
    covariance = np.linalg.inv(precision)
    return precision, covariance


@pytest.fixture(scope="session")
def rng() -> np.random.Generator:
    return np.random.default_rng(42)


@pytest.fixture(scope="session")
def gaussian_model() -> dict:
    """Small Gaussian perturbation dataset.

    Returns a dict with everything downstream tests need:
      precision, covariance, condition_means (n_conditions x n_programs),
      cells (n_total_cells x n_programs), condition_index, control_rows,
      relative_means.
    """
    seed = 7
    n_programs = 6
    n_conditions = 8  # 1 control + 7 perturbations
    cells_per_condition = 60

    rng = np.random.default_rng(seed)
    precision, covariance = _build_precision(n_programs)
    noise_scale = 0.5
    scaled_cov = covariance * noise_scale**2

    # Condition means: control at zero, perturbations get sparse shifts
    condition_means = np.zeros((n_conditions, n_programs))
    for idx in range(1, n_conditions):
        active = rng.integers(0, n_programs, size=2)
        condition_means[idx, active] = rng.standard_normal(2) * 0.8

    # Sample cells
    chol = np.linalg.cholesky(scaled_cov)
    cells_list = []
    condition_index_list = []
    for cond_idx in range(n_conditions):
        noise = rng.standard_normal((cells_per_condition, n_programs)) @ chol.T
        cells_list.append(condition_means[cond_idx] + noise)
        condition_index_list.extend([cond_idx] * cells_per_condition)

    cells = np.vstack(cells_list)
    condition_index = np.array(condition_index_list, dtype=int)
    control_rows = [0]
    relative_means = condition_means - condition_means[control_rows].mean(axis=0)

    return {
        "precision": precision,
        "covariance": scaled_cov,
        "condition_means": condition_means,
        "cells": cells,
        "condition_index": condition_index,
        "control_rows": control_rows,
        "relative_means": relative_means,
        "n_programs": n_programs,
        "n_conditions": n_conditions,
        "cells_per_condition": cells_per_condition,
    }
