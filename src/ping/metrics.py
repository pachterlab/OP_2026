"""Shared metric and serialization helpers for PING.

These small, dependency-light functions are the canonical implementations used
across the core prediction code (`ping.predict`) and the benchmark scripts under
`benchmarks/`. Consolidating them here keeps the numerical conventions -- how a
zero-norm vector, a non-finite entry, or a NaN summary value is handled -- in one
place instead of being re-derived (and quietly diverging) in each runner.
"""

from __future__ import annotations

import math

import numpy as np


def require_finite(name: str, values: np.ndarray) -> None:
    if not np.all(np.isfinite(values)):
        raise FloatingPointError(f"{name} contains non-finite values")


def cosine(x: np.ndarray, y: np.ndarray) -> float:
    """Cosine similarity over the entries finite in both inputs.

    Returns NaN when either restricted vector has zero norm.
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    if denom == 0:
        return float("nan")
    return float(x.dot(y) / denom)


def precision_norm(x: np.ndarray, precision: np.ndarray) -> float:
    """Norm of a program-space vector in the pooled Gaussian model's metric, ``sqrt(x Omega x')``."""
    x = np.asarray(x, dtype=float).reshape(-1)
    return float(np.sqrt(max(x @ np.asarray(precision, dtype=float) @ x, 0.0)))


def precision_cosine(x: np.ndarray, y: np.ndarray, precision: np.ndarray) -> float:
    """Cosine in the precision metric, ``x Omega y' / (||x||_Omega ||y||_Omega)``: the geometry PING's pair model and
    moment scale are fit in. Returns NaN when either vector has zero norm."""
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    omega = np.asarray(precision, dtype=float)
    denom = precision_norm(x, omega) * precision_norm(y, omega)
    if denom <= 1e-24:
        return float("nan")
    return float(x @ omega @ y / denom)


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation over the entries finite in both inputs.

    A constant vector has no linear association with anything and scores 0, so that a method predicting no change
    is counted in an average rather than dropped from it. Returns NaN when fewer than two paired entries remain.
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if len(x) < 2:
        return float("nan")
    x = x - x.mean()
    y = y - y.mean()
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    if denom == 0:
        return 0.0
    return float(x.dot(y) / denom)


def relative_residual_norm(observed: np.ndarray, predicted: np.ndarray) -> float:
    denom = np.linalg.norm(observed)
    if denom == 0:
        return float("nan")
    return float(np.linalg.norm(observed - predicted) / denom)


def pooled_rrmse(observed_norm: np.ndarray, residual_norm: np.ndarray) -> float:
    """RRMSE of a set of conditions from their per-condition norms: sqrt(sum ||residual||^2 / sum ||observed||^2).

    Equal to ``relative_residual_norm`` of the conditions' stacked response matrices. Conditions with a non-finite
    norm are left out; NaN when no condition remains or every observed norm is zero.
    """
    observed_norm = np.asarray(observed_norm, dtype=float).reshape(-1)
    residual_norm = np.asarray(residual_norm, dtype=float).reshape(-1)
    mask = np.isfinite(observed_norm) & np.isfinite(residual_norm)
    denom = float(np.sum(observed_norm[mask] ** 2))
    if denom == 0:
        return float("nan")
    return float(np.sqrt(np.sum(residual_norm[mask] ** 2) / denom))


def strong_effect_mask(observed_norm: np.ndarray) -> np.ndarray:
    """The stronger half of a set of conditions: those whose observed response norm is at least the median."""
    observed_norm = np.asarray(observed_norm, dtype=float).reshape(-1)
    return observed_norm >= np.median(observed_norm)


def vector_r2(observed: np.ndarray, predicted: np.ndarray) -> float:
    denom = float(np.sum((observed - observed.mean()) ** 2))
    if denom == 0:
        return float("nan")
    return float(1.0 - np.sum((observed - predicted) ** 2) / denom)


def global_r2(observed: np.ndarray, predicted: np.ndarray) -> float:
    denom = float(np.sum((observed - observed.mean(axis=0, keepdims=True)) ** 2))
    if denom == 0:
        return float("nan")
    return float(1.0 - np.sum((observed - predicted) ** 2) / denom)


def clean_json(value):
    """Recursively coerce a value into a JSON-serializable form.

    numpy scalars become Python scalars and non-finite floats become ``None`` so
    the result is always valid JSON (``json.dumps`` otherwise emits bare ``NaN``).
    """
    if isinstance(value, dict):
        return {str(key): clean_json(val) for key, val in value.items()}
    if isinstance(value, list):
        return [clean_json(item) for item in value]
    if isinstance(value, tuple):
        return [clean_json(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value
