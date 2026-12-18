#!/usr/bin/env python3
"""Run CIPHER forward prediction on Norman double-KO data.

Follows CIPHER's Figure 4 reverse-problem benchmark's math (Sigma/forward_fit),
but reads raw counts from ``data/geo_norman_gears`` -- the same
GEO-sourced K562 population used by every other Norman baseline (PING,
vanilla GEARS, scGen, scFoundation-GEARS) -- rather than CIPHER's own
Zenodo-hosted ``NormanWeissman2019_filtered.h5ad`` release. That Zenodo file
is a *different* independent preprocessing of the same underlying Norman &
Weissman 2019 experiment: it shares only ~1.7% of raw cell barcodes and only
181/237 (76%) of conditions with ``geo_norman_gears``, so using it here
would shrink this baseline's scored test set (any shared test condition
absent from the Zenodo file's 237 is dropped with no warning beyond a
smaller printed condition count) and compute Sigma on a non-identical cell
population. The Zenodo file can still be passed via ``--adata`` for a
CIPHER-paper-exact reproduction.

  - Optional expression filter (``--expression-threshold``, off by default):
    keep genes with mean raw-count expression >= threshold
  - Always keep single-KO target genes regardless of expression level

Normalization variants (``--normalization``):
  logcp10k — log1p(CP10K) (default)
  raw      — raw counts directly
  pflog    — CIPHER's own PFlog transform (cipher.fit_pflog_alpha/normalize_matrix),
             with alpha fit from control cells only, before Sigma

Sigma/forward-fit math is CIPHER's own package (cipher.compute_covariance,
cipher.forward_fit); only the double-KO composition below has no package
equivalent and stays hand-rolled here:

    delta_X ≈ u_g * Sigma[:,g]  +  noise
    u_g = (Sigma[:,g] · delta_X_g^single) / ||Sigma[:,g]||^2

For double-KO (A, B):
    delta_X_pred = u_A * Sigma[:,A] + u_B * Sigma[:,B]

Each result directory saves predictions and observations in that method's own
gene space (raw-count or pflog), so case study scatter panels correctly show
predicted vs observed within the same representation.

Output mirrors the PING / GEARS conventions understood by paper_figures.py:
  prediction_metrics_by_condition.csv
  prediction_metrics_summary.csv
  predicted_response.csv
  observed_response.csv
  timing.json

Usage:
  conda activate ping
  python benchmarks/norman/run_cipher_norman_forward.py \\
      --ping-results results \\
      --seeds 1,2,3
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import issparse

from ping.metrics import cosine, relative_residual_norm
from ping.predict.reporting import metrics_frame, summarize_metric_table


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

def _get_expression_matrix(
    X_raw: np.ndarray, normalization: str, ctrl_mask: np.ndarray, gene_arr: np.ndarray,
) -> np.ndarray:
    """Return normalized (n_cells, n_genes) matrix from raw counts.

    ``pflog`` fits its dispersion (``alpha``) from control cells only, matching
    CIPHER's own convention (``cipher.fit_pflog_alpha``) — the population Sigma
    is also estimated from.

    ``logcp10k`` applies log1p(CP10K) per cell, matching the log1p-everywhere
    convention used by every other benchmark's PING fit (``scripts/sparse_utils
    .logcp10k``'s dense equivalent -- no sparse round-trip needed since
    ``X_raw`` is already dense here).
    """
    if normalization == "pflog":
        import cipher

        print("  Fitting pflog dispersion (alpha) from control cells ...")
        alpha, pseudocount, _, _ = cipher.fit_pflog_alpha(X_raw[ctrl_mask], gene_names=gene_arr)
        print(f"  alpha={alpha:.6g}  pseudocount=1/(4*alpha)={pseudocount:.6g}")
        return cipher.normalize_matrix(X_raw, "pflog", pseudocount=pseudocount)
    if normalization == "logcp10k":
        totals = X_raw.sum(axis=1, keepdims=True)
        scale = np.divide(10000.0, totals, out=np.zeros_like(totals), where=totals > 0)
        return np.log1p(X_raw * scale)
    return X_raw  # raw: no normalization


# ---------------------------------------------------------------------------
# Condition label mapping (Zenodo → GEARS format)
# ---------------------------------------------------------------------------

def _to_gears_cond(pert: str) -> str:
    if pert == "control":
        return "ctrl"
    if "_" in pert:
        g1, g2 = pert.split("_", 1)
        return f"{g1}+{g2}"
    return f"{pert}+ctrl"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="CIPHER forward prediction on Norman double-KO data")
    ap.add_argument(
        "--adata",
        default="data/geo_norman_gears/norman/perturb_processed.h5ad",
        help=(
            "Path to the Norman AnnData: the GEO-sourced K562 population shared by every other Norman "
            "baseline (geo_norman_gears), so CIPHER's Sigma/delta_X and scored test conditions match the "
            "other methods. If the file has a 'counts' layer, raw counts are read from there and adata.X "
            "is ignored. Gene names are taken from adata.var['gene_name'] when present, otherwise from "
            "adata.var_names."
        ),
    )
    ap.add_argument(
        "--ping-results",
        default="results",
        help="Parent results directory containing the PING run directories named by --ping-dir-name-template.",
    )
    ap.add_argument(
        "--seeds", default="1,2,3",
        help="Comma-separated PING seed numbers whose test splits to evaluate on.",
    )
    ap.add_argument(
        "--ping-dir-name-template",
        required=True,
        help=(
            "Directory-name template (under --ping-results) for the PING run to read "
            "gears_split_subgroups.csv from, formatted with {seed} "
            "(e.g. norman_ping_geo_logcp10k/seed{seed})."
        ),
    )
    ap.add_argument(
        "--output-parent", default=None,
        help="Parent directory for output (default: same as --ping-results).",
    )
    ap.add_argument(
        "--normalization", choices=("raw", "pflog", "logcp10k"), default="logcp10k",
        help=(
            "'logcp10k' applies log1p(CP10K) normalization (default, the convention of every benchmark's "
            "PING fit). 'raw' uses raw counts directly. 'pflog' applies CIPHER's own PFlog transform "
            "(alpha fit from control cells)."
        ),
    )
    ap.add_argument(
        "--output-prefix", default=None,
        help="Output directory prefix (default: 'norman_cipher' for raw, 'norman_cipher_pflog' for pflog).",
    )
    ap.add_argument(
        "--expression-threshold", type=float, default=0.0,
        help="Keep genes with mean raw-count control expression >= this value (0 to disable, default).",
    )
    ap.add_argument(
        "--min-samples", type=int, default=100,
        help="Drop perturbations with fewer than this many cells (matches CIPHER get_data default).",
    )
    return ap.parse_args()


def main() -> None:
    args   = parse_args()
    seeds  = [int(s) for s in args.seeds.split(",")]
    ping_parent = Path(args.ping_results)
    out_parent  = Path(args.output_parent) if args.output_parent else ping_parent

    default_prefix = {
        "raw": "norman_cipher",
        "pflog": "norman_cipher_pflog",
        "logcp10k": "norman_cipher_logcp10k",
    }[args.normalization]
    out_prefix = args.output_prefix or default_prefix

    t0 = time.time()

    print(f"Loading {args.adata} ...")
    import scanpy as sc
    adata = sc.read_h5ad(args.adata)
    print(f"  {adata.n_obs} cells × {adata.n_vars} genes  [normalization={args.normalization}]")

    # Map condition labels from Zenodo format to GEARS format
    if "perturbation" in adata.obs.columns and "condition" not in adata.obs.columns:
        adata.obs["condition"] = adata.obs["perturbation"].apply(_to_gears_cond)
    conds_series = adata.obs["condition"].astype(str)

    # Min-samples filter: drop perturbations with < min_samples cells (matches CIPHER get_data)
    pert_col = "perturbation" if "perturbation" in adata.obs.columns else "condition"
    pert_counts = adata.obs[pert_col].value_counts()
    valid_perts = pert_counts[pert_counts >= args.min_samples].index.tolist()
    adata = adata[adata.obs[pert_col].isin(valid_perts)].copy()
    conds_series = adata.obs["condition"].astype(str)
    print(f"  After min-samples filter (>= {args.min_samples} cells): {conds_series.nunique()} conditions")

    # Gene names for condition-gene matching: use symbols when available (e.g. GEARS file
    # stores Ensembl IDs in var_names but gene symbols in var["gene_name"])
    if "gene_name" in adata.var.columns:
        _gene_names = adata.var["gene_name"].astype(str).to_numpy()
    else:
        _gene_names = adata.var_names.astype(str).to_numpy()

    # Identify design genes (single-KO targets — always kept through expression filter)
    design_genes = set()
    for c in conds_series.unique():
        if c.endswith("+ctrl"):
            g = c.replace("+ctrl", "")
            if g in set(_gene_names):
                design_genes.add(g)

    # Raw counts: prefer layers["counts"] (GEARS file) over adata.X (Zenodo file)
    def _raw_counts(obj) -> np.ndarray:
        src = obj.layers["counts"] if "counts" in obj.layers else obj.X
        return src.toarray() if issparse(src) else np.array(src, dtype=np.float64)

    # Expression filter on raw counts
    if args.expression_threshold > 0:
        gene_means = _raw_counts(adata).mean(axis=0)
        keep_mask = (gene_means >= args.expression_threshold) | np.array(
            [g in design_genes for g in _gene_names]
        )
        adata = adata[:, keep_mask]
        _gene_names = _gene_names[keep_mask]
        print(f"  After expression filter (mean >= {args.expression_threshold}): {adata.n_vars} genes")

    gene_arr = _gene_names
    gene_to_idx = {g: i for i, g in enumerate(gene_arr)}
    n_genes = len(gene_arr)

    # Load raw counts then apply normalization (pflog's alpha is fit from control cells only)
    import cipher

    X_raw = _raw_counts(adata)
    conds_series = adata.obs["condition"].astype(str)
    ctrl_mask = (conds_series == "ctrl").values
    X_all = _get_expression_matrix(X_raw, args.normalization, ctrl_mask, gene_arr)

    X0 = X_all[ctrl_mask]
    ctrl_mean = X0.mean(axis=0)

    print(f"  Computing Sigma ({n_genes} × {n_genes}) from {X0.shape[0]} control cells ...")
    Sigma = cipher.compute_covariance(X0)

    print("  Computing per-condition delta_X ...")
    conds_all = conds_series.unique().tolist()
    delta_X: dict[str, np.ndarray] = {}
    for cond in conds_all:
        if cond == "ctrl":
            continue
        mask = (conds_series == cond).values
        delta_X[cond] = X_all[mask].mean(axis=0) - ctrl_mean

    t_setup = time.time() - t0
    print(f"  Setup done in {t_setup:.1f}s")

    # Fit u_g from single-KO conditions
    single_ko_conds = [c for c in delta_X if c.endswith("+ctrl")]
    gene_to_u: dict[str, float] = {}
    for cond in single_ko_conds:
        gene = cond.replace("+ctrl", "")
        if gene not in gene_to_idx:
            continue
        gi = gene_to_idx[gene]
        a_hat, _ = cipher.forward_fit(Sigma[:, gi], delta_X[cond])
        if not np.isfinite(a_hat):
            continue
        gene_to_u[gene] = a_hat

    print(f"  Fitted u_g for {len(gene_to_u)} single-KO genes")

    # Single-KO in-sample metrics (seed-independent: Sigma and u_g use all data)
    single_ko_rows = []
    for cond in single_ko_conds:
        gene = cond.replace("+ctrl", "")
        if gene not in gene_to_u or gene not in gene_to_idx:
            continue
        gi   = gene_to_idx[gene]
        obs  = delta_X[cond]
        pred = gene_to_u[gene] * Sigma[:, gi]
        rn   = relative_residual_norm(obs, pred)
        single_ko_rows.append({
            "gene":                      gene,
            "condition_id":              cond,
            "u_g":                       gene_to_u[gene],
            "cosine_sigma_delta":        cosine(Sigma[:, gi], obs),
            "cosine_observed_predicted": cosine(obs, pred),
            "relative_residual_norm":    rn,
            "r2":                        1.0 - rn ** 2,
            "rmse":                      float(np.sqrt(np.mean((pred - obs) ** 2))),
            "observed_norm":             float(np.linalg.norm(obs)),
            "predicted_norm":            float(np.linalg.norm(pred)),
            "normalization":             args.normalization,
        })
    sko_path = out_parent / f"{out_prefix}_single_ko_metrics_{args.normalization}.csv"
    pd.DataFrame(single_ko_rows).to_csv(sko_path, index=False)
    print(f"  Single-KO metrics saved → {sko_path}  (n={len(single_ko_rows)})")

    # Per-seed evaluation
    for seed in seeds:
        ping_dir = ping_parent / args.ping_dir_name_template.format(seed=seed)
        out_dir  = out_parent  / f"{out_prefix}/seed{seed}"
        out_dir.mkdir(parents=True, exist_ok=True)

        split_path = ping_dir / "gears_split_subgroups.csv"
        if not split_path.exists():
            print(f"Seed {seed}: split file not found at {split_path}, skipping")
            continue
        try:
            split_df = pd.read_csv(split_path)
        except Exception as exc:
            print(f"Seed {seed}: could not read split file ({exc}), skipping")
            continue
        if split_df.empty:
            print(f"Seed {seed}: split file is empty, skipping")
            continue
        test_conds = set(split_df[split_df["split_family"] == "test"]["condition"].tolist())

        dko_all  = [c for c in delta_X if "+" in c and "ctrl" not in c]
        dko_test = [c for c in dko_all if c in test_conds]

        print(f"\nSeed {seed}: {len(dko_test)} test double-KO conditions")

        t_pred = time.time()
        conditions = []
        obs_list, pred_list = [], []
        extra_rows = []

        for cond in dko_all:
            gene_parts = [g for g in cond.split("+") if g != "ctrl"]
            if len(gene_parts) != 2:
                continue
            gene_a, gene_b = gene_parts

            u_a = gene_to_u.get(gene_a)
            u_b = gene_to_u.get(gene_b)
            obs  = delta_X[cond]

            if u_a is not None and gene_a in gene_to_idx and \
               u_b is not None and gene_b in gene_to_idx:
                pred = u_a * Sigma[:, gene_to_idx[gene_a]] + \
                       u_b * Sigma[:, gene_to_idx[gene_b]]
            elif u_a is not None and gene_a in gene_to_idx:
                pred = u_a * Sigma[:, gene_to_idx[gene_a]]
            elif u_b is not None and gene_b in gene_to_idx:
                pred = u_b * Sigma[:, gene_to_idx[gene_b]]
            else:
                pred = np.zeros(n_genes)

            split = "test" if cond in test_conds else "train"
            conditions.append(cond)
            obs_list.append(obs)
            pred_list.append(pred)
            extra_rows.append({
                "condition_id":      cond,
                "model":             "cipher",
                "condition":         cond,
                "n_perturbed_genes": 2,
                "gene_a":            gene_a,
                "gene_b":            gene_b,
                "split":             split,
            })

        t_pred = time.time() - t_pred

        obs_arr = np.stack(obs_list)
        pred_arr = np.stack(pred_list)
        extra_df = pd.DataFrame(extra_rows)
        per_cond_df = metrics_frame(conditions, obs_arr, pred_arr, extra_columns=extra_df)
        per_cond_df.to_csv(out_dir / "prediction_metrics_by_condition.csv", index=False)

        # Save obs/pred in this method's own gene space
        pd.DataFrame(dict(zip(conditions, obs_list)), index=gene_arr).T.to_csv(out_dir / "observed_response.csv")
        pd.DataFrame(dict(zip(conditions, pred_list)), index=gene_arr).T.to_csv(out_dir / "predicted_response.csv")

        rng = np.random.default_rng(seed)
        split_map = dict(zip(extra_df["condition_id"], extra_df["split"]))
        cond_idx = {c: i for i, c in enumerate(conditions)}
        test_conds_list = [c for c in conditions if split_map[c] == "test"]
        summary_rows = []
        for label, conds in [("test", test_conds_list), ("all_eval", conditions)]:
            if not conds:
                continue
            idx = [cond_idx[c] for c in conds]
            metrics_sub = per_cond_df[per_cond_df["condition_id"].isin(conds)]
            s = summarize_metric_table(metrics_sub, obs_arr[idx], pred_arr[idx], rng=rng)
            s["model"] = "cipher"
            s["stratum"] = label
            summary_rows.append(s)
        pd.DataFrame(summary_rows).to_csv(
            out_dir / "prediction_metrics_summary.csv", index=False)

        with open(out_dir / "timing.json", "w") as f:
            json.dump({"wall_seconds": t_setup + t_pred}, f)

        print(f"  Saved to {out_dir}/")
        if summary_rows:
            s = summary_rows[0]
            print(f"  Test cosine: {s['mean_cosine']:.4f}  rel-norm: {s['mean_relative_residual_norm']:.4f}  R2: {s['global_r2']:.4f}")

    print(f"\nTotal wall time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
