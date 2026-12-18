"""Normal-normal empirical-Bayes shrinkage of control-relative effects: the one implementation every PING path uses."""

from __future__ import annotations

import numpy as np


def normal_normal_shrinkage(
    effects: np.ndarray,
    sampling_var: np.ndarray,
    prior_rows: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shrink each effect toward zero by ``tau^2 / (tau^2 + s^2)``.

    ``effects`` and ``sampling_var`` are rows x features (an effect and its sampling variance s^2). The prior variance
    tau^2 is estimated per feature by moments over ``prior_rows`` (default: every row): the variance of the effects
    across those rows minus their mean sampling variance, floored at zero. Rows outside ``prior_rows`` (a control
    row, for instance) are shrunk with the same prior. Returns ``(shrunk, weights, prior_var)``.
    """
    effects = np.asarray(effects, dtype=float)
    sampling_var = np.asarray(sampling_var, dtype=float)
    if effects.shape != sampling_var.shape:
        raise ValueError(f"effects are {effects.shape} but sampling_var is {sampling_var.shape}")
    rows = slice(None) if prior_rows is None else np.asarray(prior_rows, dtype=int)
    effect_var = np.var(effects[rows], axis=0, ddof=1)
    prior_var = np.maximum(effect_var - sampling_var[rows].mean(axis=0), 0.0)
    denom = prior_var.reshape(1, -1) + sampling_var
    weights = np.divide(np.broadcast_to(prior_var.reshape(1, -1), sampling_var.shape), denom,
                        out=np.zeros_like(sampling_var), where=denom > 0)
    return weights * effects, weights, prior_var
