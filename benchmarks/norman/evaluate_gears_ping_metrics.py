#!/usr/bin/env python3
"""Compute PING-compatible metrics from a GEARS-style Norman result directory.

Reads a raw ``observed_mean_expression.csv`` and
``predicted_mean_expression.csv`` (plus a ``gears_split_conditions.csv`` in
the same directory) plus the Norman AnnData to get the control mean, then
writes:

  * ``prediction_metrics_by_condition.csv``
  * ``prediction_metrics_summary.csv``  (compatible with paper_figures.py)
  * ``observed_response.csv``           (obs_mean - ctrl_mean, for case-study bars)
  * ``predicted_response.csv``          (pred_mean - ctrl_mean)
  * ``ctrl_mean.csv``                   (cached ctrl mean; reused if present)

Despite the filename, this is not GEARS-exclusive: any method that saves
per-condition raw mean expression in this same three-file shape can reuse it
via ``--model-label``/``--target-label`` (AttentionPert and Scouter write
their raw mean-expression predictions following vanilla GEARS's
``save_condition_means`` convention, then call this script rather than
deriving the control-relative response themselves).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ping.predict.reporting import metrics_frame, summarize_metric_table


def _ctrl_mean(adata_path: Path, ctrl_mean_path: Path, normalization: str = "none") -> np.ndarray:
    """``normalization='none'`` (default) trusts adata.X as already the right
    representation -- correct for vanilla GEARS/AttentionPert/scFoundation-
    GEARS, which all consume GEARS's own baked-in log-normalized .X directly
    and never re-derive it (geo_norman_gears's .X is log1p-of-normalized
    counts, not raw). ``normalization='logcp10k'`` instead applies
    log1p(CP10K) to layers['counts'] -- use this for a method (e.g. Scouter)
    whose own script normalizes its predictions to logcp10k itself rather
    than trusting the file's baked-in .X, per the project-wide logcp10k
    convention -- passing 'none' here for such a method would silently
    subtract a
    different-representation ctrl mean from its logcp10k-space predictions.
    The two normalizations are cached to different --ctrl-mean-cache paths by
    convention (caller's responsibility), since a cache computed under one
    normalization is silently wrong for the other."""
    if ctrl_mean_path.exists():
        return pd.read_csv(ctrl_mean_path, index_col=0).iloc[0].to_numpy(dtype=float)

    import scanpy as sc
    import scipy.sparse as sp

    adata = sc.read_h5ad(adata_path)
    mask = (adata.obs["condition"].astype(str) == "ctrl").to_numpy()
    if normalization == "logcp10k":
        if "counts" not in adata.layers:
            raise ValueError("logcp10k requires adata.layers['counts'] (raw integer counts).")
        import sys as _sys
        _sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
        from ping.fit import normalize_matrix
        x = normalize_matrix(adata.layers["counts"][mask], "logcp10k", keep_sparse=True)
    elif normalization == "none":
        x = adata.X[mask]
    else:
        raise ValueError(f"Unknown normalization: {normalization!r}")
    if sp.issparse(x):
        mean = np.asarray(x.mean(axis=0)).ravel()
    else:
        mean = np.asarray(x, dtype=float).mean(axis=0)

    pd.DataFrame(mean[None, :], columns=adata.var_names).to_csv(ctrl_mean_path)
    print(f"Saved ctrl mean ({normalization}) → {ctrl_mean_path}")
    return mean


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gears-dir", required=True,
                   help="GEARS output directory (has observed/predicted_mean_expression.csv)")
    p.add_argument("--adata",
                   default="data/geo_norman_gears/norman/perturb_processed.h5ad",
                   help="Norman processed AnnData for ctrl mean (2.1 GB; cached after first run)")
    p.add_argument("--ctrl-mean-cache",
                   default="data/geo_norman_ctrl_mean.csv",
                   help="Cache path for ctrl mean expression vector (auto-computed from adata; "
                        "dataset-specific name since the cache silently mismatches in shape if "
                        "reused across a different --adata gene panel)")
    p.add_argument("--seed", type=int, default=0,
                   help="RNG seed for summarize_metric_table's bootstrap CI / permutation p-value.")
    p.add_argument("--model-label", default="gears",
                   help="Value written to the 'model' column (default 'gears'; set this when "
                        "reusing this script for another gene-space baseline that also writes "
                        "raw observed/predicted_mean_expression.csv + gears_split_conditions.csv "
                        "into --gears-dir, e.g. 'attentionpert' or 'scouter').")
    p.add_argument("--target-label", default="gene_space",
                   help="Value written to the 'target' column (default 'gene_space').")
    p.add_argument("--normalization", choices=("none", "logcp10k"), default="none",
                   help="'none' (default) trusts adata.X as already the right representation -- "
                        "correct for GEARS/AttentionPert/scFoundation-GEARS, which consume GEARS's own "
                        "baked-in log-normalized .X directly. 'logcp10k' instead derives the ctrl mean "
                        "from layers['counts'] via log1p(CP10K) -- use this for a method (e.g. Scouter) "
                        "whose own predictions are in logcp10k space, not GEARS's native .X space. Use a "
                        "--ctrl-mean-cache path specific to the chosen normalization (a cache computed "
                        "under one is silently wrong for the other).")
    p.add_argument("--split-conditions-csv", default=None,
                   help="Split file (condition, split, n_perturbed_genes). Default <gears-dir>/"
                        "gears_split_conditions.csv; pass the standard split's file for runs that do not write "
                        "one (run_gears_norman_all_singles.py).")
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)

    gears_dir = Path(args.gears_dir)
    adata_path = Path(args.adata)
    ctrl_mean_path = Path(args.ctrl_mean_cache)

    ctrl = _ctrl_mean(adata_path, ctrl_mean_path, args.normalization)
    n_genes = len(ctrl)

    obs_df = pd.read_csv(gears_dir / "observed_mean_expression.csv", index_col=0)
    pred_df = pd.read_csv(gears_dir / "predicted_mean_expression.csv", index_col=0)

    splits_df = pd.read_csv(args.split_conditions_csv or gears_dir / "gears_split_conditions.csv")
    splits = dict(zip(splits_df["condition"], splits_df["split"]))
    n_genes_map = dict(zip(splits_df["condition"], splits_df["n_perturbed_genes"]))

    obs_arr = obs_df.to_numpy(dtype=float)
    pred_arr = pred_df.reindex(index=obs_df.index).to_numpy(dtype=float)
    obs_resp_all = obs_arr - ctrl[None, :]
    pred_resp_all = pred_arr - ctrl[None, :]
    conditions = list(obs_df.index)

    extra_rows = []
    for cond in conditions:
        n_g = n_genes_map.get(cond, int("+" in cond and cond.replace("+ctrl", "") != cond))
        gene_parts = [g for g in cond.split("+") if g != "ctrl"]
        extra_rows.append({
            "condition_id": cond,
            "model": args.model_label,
            "target": args.target_label,
            "condition": cond,
            "n_perturbed_genes": n_g,
            "gene_a": gene_parts[0] if len(gene_parts) >= 1 else None,
            "gene_b": gene_parts[1] if len(gene_parts) >= 2 else None,
            "split": splits.get(cond, "unknown"),
        })
    extra_df = pd.DataFrame(extra_rows)

    by_cond_df = metrics_frame(conditions, obs_resp_all, pred_resp_all, extra_columns=extra_df)
    by_cond_df.to_csv(gears_dir / "prediction_metrics_by_condition.csv", index=False)
    print(f"Wrote {len(by_cond_df)} conditions → {gears_dir / 'prediction_metrics_by_condition.csv'}")

    # Summaries by stratum
    cond_idx = {cond: i for i, cond in enumerate(conditions)}
    split_map = dict(zip(extra_df["condition_id"], extra_df["split"]))
    n_genes_map_lookup = dict(zip(extra_df["condition_id"], extra_df["n_perturbed_genes"]))
    test_conds = [c for c in conditions if split_map[c] == "test"]
    test_pair = [c for c in test_conds if n_genes_map_lookup[c] == 2]
    test_single = [c for c in test_conds if n_genes_map_lookup[c] == 1]

    summary_rows = []
    for stratum, conds in [
        ("test", test_conds),
        ("test_pair", test_pair),
        ("test_single", test_single),
    ]:
        if not conds:
            continue
        idx = [cond_idx[c] for c in conds]
        obs_sub, pred_sub = obs_resp_all[idx], pred_resp_all[idx]
        metrics_sub = by_cond_df[by_cond_df["condition_id"].isin(conds)]
        s = summarize_metric_table(metrics_sub, obs_sub, pred_sub, rng=rng)
        s["model"] = args.model_label
        s["target"] = args.target_label
        s["stratum"] = stratum
        summary_rows.append(s)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(gears_dir / "prediction_metrics_summary.csv", index=False)
    print(f"Wrote summary → {gears_dir / 'prediction_metrics_summary.csv'}")

    # Response CSVs for case-study bars (conditions × genes)
    obs_resp_df = pd.DataFrame(
        obs_arr - ctrl[None, :],
        index=obs_df.index,
        columns=obs_df.columns,
    )
    pred_resp_df = pd.DataFrame(
        pred_arr - ctrl[None, :],
        index=obs_df.index,
        columns=obs_df.columns,
    )
    obs_resp_df.to_csv(gears_dir / "observed_response.csv")
    pred_resp_df.to_csv(gears_dir / "predicted_response.csv")
    print(f"Wrote response CSVs ({obs_resp_df.shape}) → {gears_dir}/")


if __name__ == "__main__":
    main()
