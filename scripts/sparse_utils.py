"""Sparse matrix preprocessing utilities shared across data preparation scripts."""

from __future__ import annotations

import numpy as np
from scipy import sparse


def as_csr_float(matrix):
    if sparse.issparse(matrix):
        return matrix.tocsr().astype(np.float64)
    return sparse.csr_matrix(np.asarray(matrix, dtype=np.float64))


def logcp10k(counts):
    """log1p of counts per 10,000, sparse in and out: the same computation as
    ``ping.fit.normalize_matrix(counts, "logcp10k", keep_sparse=True)`` (tests/test_reported_paths.py checks they
    agree). Kept only for scripts that run in an environment without ``ping`` (run_scouter_norman_ping.py)."""
    totals = np.asarray(counts.sum(axis=1)).reshape(-1)
    scale = np.divide(10000.0, totals, out=np.zeros_like(totals, dtype=np.float64), where=totals > 0)
    normalized = counts.multiply(scale[:, None]).tocsr()
    normalized.data = np.log1p(normalized.data)
    return normalized

