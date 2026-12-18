#!/usr/bin/env python3
"""Sensitivity of PING's precision matrix to the number of conditions / cells, on the K562 CRISPRa (Norman)
screen's reported basis: the program scores of the logcp10k fit
(``prepare_norman_program_scores.py``'s h5ad). The reference Omega_full is ``ping.fit.cell_residual_precision`` on
every cell, exactly the precision the pair model uses.

Three experiments, run in two modes:
  cell-residuals   — each cell contributes (x_cell - cond_mean) to the sample matrix; PING's default, used by
                     every reported benchmark. Subsamples are refit at the full-data cross-validated alpha.
  cond-responses   — each perturbed condition contributes its mean relative to control (``ping-fit --network-data
                     condition-responses``). Subsamples re-select alpha by cross-validation, since a handful of
                     conditions cannot support the full-data penalty.

Experiments:
  1. Vary number of conditions (both modes).
  2. Cap cells per condition (cell-residuals only; cond-responses has no cell axis).

A CV-alpha pass at selected n-conditions values shows how regularisation tracks data quantity.

Outputs (all written to --output-dir, default results/precision_sensitivity/):
  conditions_sensitivity.csv      — Pearson r vs n_conditions, cell-residuals mode
  conditions_sensitivity_cr.csv   — same, condition-responses mode
  cells_sensitivity.csv           — Pearson r vs cells_per_condition cap
  alpha_vs_conditions.csv         — CV alpha vs n_conditions, cell-residuals
  alpha_vs_conditions_cr.csv      — CV alpha vs n_conditions, cond-responses
  run_meta.json                   — alphas, counts, sanity-check correlations

Usage
-----
  Run as the ``precision-sensitivity`` workflow (scripts/reproduce_results.py).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from ping.fit import cell_residual_precision, estimate_precision, graphical_lasso_precision

_CONDITION_GRID  = [10, 20, 40, 75, 105, 150, 200]   # < n_conditions_full
_CELLS_CAP_GRID  = [10, 20, 50, 100, 200, 500]        # cells per condition cap
_N_REPS          = 5
_CV_COND_POINTS  = [10, 30, 75, 150]                  # points where we also run CV


def _pearson_upper(A: np.ndarray, B: np.ndarray) -> float:
    n = A.shape[0]
    idx = np.triu_indices(n, k=1)
    a, b = A[idx], B[idx]
    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _pool_residuals(
    X_dense: np.ndarray,
    cond_col: np.ndarray,
    condition_order: list[str],
    design_var_idx: np.ndarray,
    cells_cap: int | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Pool within-condition residuals for selected conditions."""
    blocks = []
    for cond in condition_order:
        cell_idx = np.where(cond_col == cond)[0]
        if cells_cap is not None and len(cell_idx) > cells_cap:
            cell_idx = rng.choice(cell_idx, cells_cap, replace=False)
        Xc = X_dense[np.ix_(cell_idx, design_var_idx)]
        cond_mean = Xc.mean(axis=0)
        blocks.append(Xc - cond_mean)
    return np.vstack(blocks)


def _fit_cv(pooled: np.ndarray, cv: int = 5) -> tuple[np.ndarray, float]:
    _, precision, details = estimate_precision(pooled, "graphical-lasso-cv",
                                               ridge=1e-6, glasso_cv_folds=cv)
    alpha = details.get("graphical_lasso_alpha", float("nan"))
    return precision, float(alpha)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adata",
                    default="data/norman_ping_program_scores_logcp10k.h5ad",
                    help="Program-score h5ad (cells x programs in .X, obs['condition'], control 'ctrl').")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--n-reps", type=int, default=_N_REPS)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # ---- Load program scores ----
    t0 = time.time()
    print(f"Loading {args.adata} ...")
    adata = sc.read_h5ad(args.adata)
    X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    X = np.asarray(X, dtype=np.float64)
    cond_col = adata.obs["condition"].astype(str).to_numpy()
    n_genes = X.shape[1]
    design_var_idx = np.arange(n_genes)

    all_conditions = sorted(set(cond_col.tolist()))
    n_conditions_full = len(all_conditions)
    n_cells_full = len(X)
    print(f"  {n_conditions_full} conditions, {n_cells_full} cells, {n_genes} programs")

    # ---- Reference Omega: the reported precision (cell residuals of every cell, input order) ----
    Omega_full, _ = cell_residual_precision(X, cond_col)

    # ---- Fit full data to get reference alpha ----
    print("Fitting full-data GCV to get reference alpha ...")
    t1 = time.time()
    pooled_full = _pool_residuals(X, cond_col, all_conditions, design_var_idx)
    Omega_ref, alpha_full = _fit_cv(pooled_full)
    print(f"  alpha_full = {alpha_full:.5f}  ({time.time()-t1:.1f}s)")
    # Sanity check: pooling residuals condition by condition reproduces the reported precision
    corr_ref = _pearson_upper(Omega_ref, Omega_full)
    print(f"  Pearson r(Omega_cv, Omega_reported) = {corr_ref:.4f}")

    meta = {
        "adata":              args.adata,
        "n_programs":         n_genes,
        "n_conditions_full":  n_conditions_full,
        "n_cells_full":       int(n_cells_full),
        "alpha_full":         alpha_full,
        "pearson_r_ref_check": float(corr_ref),
    }
    with open(out_dir / "run_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    # ---- Experiment 1: vary number of conditions ----
    print("\n=== Experiment 1: n_conditions sensitivity ===")
    cond_rows = []
    for k in sorted(set(_CONDITION_GRID + [n_conditions_full])):
        if k > n_conditions_full:
            continue
        n_reps_k = 1 if k == n_conditions_full else args.n_reps
        for rep in range(n_reps_k):
            sampled = (all_conditions if k == n_conditions_full
                       else rng.choice(all_conditions, k, replace=False).tolist())
            pooled = _pool_residuals(X, cond_col, sampled, design_var_idx)
            Omega_k = graphical_lasso_precision(pooled, alpha_full)
            r = _pearson_upper(Omega_k, Omega_full)
            n_cells_k = pooled.shape[0]
            cond_rows.append({
                "n_conditions": k,
                "rep":          rep,
                "pearson_r":    r,
                "n_cells":      n_cells_k,
            })
            print(f"  k={k:4d}  rep={rep}  r={r:.4f}  cells={n_cells_k}")
    pd.DataFrame(cond_rows).to_csv(out_dir / "conditions_sensitivity.csv", index=False)

    # ---- CV alpha vs n_conditions, cell-residuals ----
    print("\n=== CV alpha vs n_conditions (cell-residuals) ===")
    alpha_rows = []
    for k in _CV_COND_POINTS:
        if k > n_conditions_full:
            continue
        for rep in range(min(3, args.n_reps)):
            sampled = rng.choice(all_conditions, k, replace=False).tolist()
            pooled = _pool_residuals(X, cond_col, sampled, design_var_idx)
            _, alpha_k = _fit_cv(pooled)
            alpha_rows.append({"n_conditions": k, "rep": rep, "alpha_cv": alpha_k})
            print(f"  k={k:4d}  rep={rep}  alpha={alpha_k:.5f}")
    alpha_rows.append({"n_conditions": n_conditions_full, "rep": 0, "alpha_cv": alpha_full})
    pd.DataFrame(alpha_rows).to_csv(out_dir / "alpha_vs_conditions.csv", index=False)

    # ---- Condition-responses mode setup ----
    print("\n=== Computing condition means for condition-responses mode ===")
    cond_means_design = {}
    for cond in all_conditions:
        ci = np.where(cond_col == cond)[0]
        cond_means_design[cond] = X[np.ix_(ci, design_var_idx)].mean(axis=0)
    ctrl_mean_design = cond_means_design["ctrl"]
    perturbed_conds = [c for c in all_conditions if c != "ctrl"]
    # Matrix of perturbed condition means relative to control: (n_perturbed, n_genes)
    cr_matrix = np.array([cond_means_design[c] - ctrl_mean_design for c in perturbed_conds])
    n_perturbed = len(perturbed_conds)
    print(f"  Condition-responses matrix: {cr_matrix.shape}")

    print("Fitting full condition-responses GCV ...")
    t1 = time.time()
    Omega_cr_full, alpha_cr = _fit_cv(cr_matrix)
    print(f"  alpha_cr = {alpha_cr:.5f}  ({time.time()-t1:.1f}s)")
    meta["alpha_cr"] = alpha_cr
    meta["n_perturbed_full"] = n_perturbed
    with open(out_dir / "run_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    # ---- Experiment 1b: n_conditions sensitivity, condition-responses ----
    # CV per subsample: k can be below the number of programs, so the full-data alpha is too small.
    print("\n=== Experiment 1b: n_conditions sensitivity (condition-responses) ===")
    cr_cond_grid = sorted(set(_CONDITION_GRID + [n_perturbed]))
    cr_rows = []
    cr_alpha_rows = []
    for k in cr_cond_grid:
        if k > n_perturbed:
            continue
        n_reps_k = 1 if k == n_perturbed else args.n_reps
        cv_k = min(5, k - 1) if k > 5 else max(2, k - 1)
        for rep in range(n_reps_k):
            if k == n_perturbed:
                samples = cr_matrix
            else:
                idx = rng.choice(n_perturbed, k, replace=False)
                samples = cr_matrix[idx]
            Omega_k, alpha_k = _fit_cv(samples, cv=cv_k)
            r = _pearson_upper(Omega_k, Omega_cr_full)
            cr_rows.append({"n_conditions": k, "rep": rep, "pearson_r": r})
            cr_alpha_rows.append({"n_conditions": k, "rep": rep, "alpha_cv": alpha_k})
            print(f"  k={k:4d}  rep={rep}  r={r:.4f}  alpha={alpha_k:.5f}")
    pd.DataFrame(cr_rows).to_csv(out_dir / "conditions_sensitivity_cr.csv", index=False)
    pd.DataFrame(cr_alpha_rows).to_csv(out_dir / "alpha_vs_conditions_cr.csv", index=False)

    # ---- Experiment 2: vary cells per condition ----
    print("\n=== Experiment 2: cells_per_condition sensitivity ===")
    cells_rows = []
    for cap in _CELLS_CAP_GRID:
        for rep in range(args.n_reps):
            pooled = _pool_residuals(X, cond_col, all_conditions,
                                     design_var_idx, cells_cap=cap, rng=rng)
            Omega_k = graphical_lasso_precision(pooled, alpha_full)
            r = _pearson_upper(Omega_k, Omega_full)
            n_cells_k = pooled.shape[0]
            cells_rows.append({
                "cells_cap": cap,
                "rep":       rep,
                "pearson_r": r,
                "n_cells":   n_cells_k,
            })
            print(f"  cap={cap:5d}  rep={rep}  r={r:.4f}  cells={n_cells_k}")
    # Full (no cap)
    Omega_nocap = graphical_lasso_precision(pooled_full, alpha_full)
    r_nocap = _pearson_upper(Omega_nocap, Omega_full)
    cells_rows.append({
        "cells_cap": int(np.max([adata.obs["condition"].value_counts().max()])),
        "rep":       0, "pearson_r": r_nocap, "n_cells": int(n_cells_full),
    })
    pd.DataFrame(cells_rows).to_csv(out_dir / "cells_sensitivity.csv", index=False)

    # ---- Experiment 2b: cells per condition, condition-responses ----
    # Subsample cells within each condition, recompute condition means from those
    # cells, then fit Ω_cr on the noisy means.  Uses CV per subsample.
    print("\n=== Experiment 2b: cells_per_condition sensitivity (condition-responses) ===")
    cells_cr_rows = []
    for cap in _CELLS_CAP_GRID:
        for rep in range(args.n_reps):
            sub_means = {}
            for cond in all_conditions:
                ci = np.where(cond_col == cond)[0]
                if len(ci) > cap:
                    ci = rng.choice(ci, cap, replace=False)
                sub_means[cond] = X[np.ix_(ci, design_var_idx)].mean(axis=0)
            ctrl_mean_sub = sub_means["ctrl"]
            cr_sub = np.array([sub_means[c] - ctrl_mean_sub for c in perturbed_conds])
            Omega_k, _ = _fit_cv(cr_sub)
            r = _pearson_upper(Omega_k, Omega_cr_full)
            cells_cr_rows.append({"cells_cap": cap, "rep": rep, "pearson_r": r})
            print(f"  cap={cap:5d}  rep={rep}  r={r:.4f}")
    pd.DataFrame(cells_cr_rows).to_csv(out_dir / "cells_sensitivity_cr.csv", index=False)

    print(f"\nDone in {time.time()-t0:.1f}s. Results in {out_dir}/")


if __name__ == "__main__":
    main()
