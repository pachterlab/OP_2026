#!/usr/bin/env python3
"""Run an scGen latent-arithmetic baseline on Norman double-KO data.

scGen has no native mechanism for combinatorial genetic perturbations (unlike
GEARS/PING, it has no gene-similarity graph to extrapolate to an unseen gene),
so this mirrors the CIPHER forward baseline's convention
(run_cipher_norman_forward.py): a single-gene "effect" is estimated for every
gene that appears as its own knockdown condition anywhere in the dataset
(independent of the per-seed GEARS train/test split -- the same all-singles
convention CIPHER's u_g fit uses), and a held-out double-knockdown condition
is predicted by composing the two single-gene effects. The composition here
is scGen's own latent-arithmetic: the VAE is trained once on control and
single-gene-knockdown cells, a per-gene latent shift is estimated as
mean(latent(gene cells)) - mean(latent(control cells)), and a double-KO
prediction decodes control_latent + shift_A + shift_B. This is the same
additive-in-latent-space approach already used for the PBMC drug-pair scGen
benchmark (run_scgen_pbmc_drug_panel.py), applied here to genes instead of
drugs.

Because the VAE never sees any double-gene condition's cells during training,
and single-gene effects are estimated the same way for every seed, scGen
training and delta estimation happens once; only the train/test labelling of
double-KO conditions changes across the three GEARS seeds (matching
run_cipher_norman_forward.py's structure).

Output mirrors the PING / GEARS / CIPHER conventions understood by
paper_figures.py:
  prediction_metrics_by_condition.csv
  prediction_metrics_summary.csv
  predicted_response.csv
  observed_response.csv
  timing.json

Usage:
  conda activate ping-cpa
  python benchmarks/norman/run_scgen_norman_genetic.py \\
      --adata data/geo_norman_gears/norman/perturb_processed.h5ad \\
      --ping-results results \\
      --seeds 1,2,3
"""

from __future__ import annotations

import sys
from pathlib import Path

# For `from sparse_utils import logcp10k` below -- mirrors
# run_gears_norman_ping.py's own identical path setup (its module-level
# `sys.path.insert` one-liner, spelled out here instead).
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy.sparse import issparse

from ping.metrics import cosine, relative_residual_norm
from ping.predict.reporting import metrics_frame, summarize_metric_table
from ping.fit import normalize_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "helpers"))
from gears_style_metrics import de_indices_by_condition, gears_condition_metrics, summarize_gears_metrics  # noqa: E402


def _dense(x) -> np.ndarray:
    return x.toarray() if issparse(x) else np.asarray(x)


def _decode_latent(model, latent: np.ndarray) -> np.ndarray:
    import torch

    with torch.no_grad():
        decoded = model.module.generative(torch.as_tensor(latent, dtype=torch.float32))["px"]
    return decoded.cpu().numpy()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="scGen latent-arithmetic baseline on Norman double-KO data")
    ap.add_argument(
        "--adata",
        default="data/geo_norman_gears/norman/perturb_processed.h5ad",
        help="GEARS/Norman processed AnnData file, condition labels already in GEARS format.",
    )
    ap.add_argument(
        "--normalization",
        choices=("none", "logcp10k"),
        default="none",
        help=(
            "'none' (default) trusts adata.X as already the correct representation -- only correct when "
            "--adata points at a file whose .X is already log1p(CP10K). 'logcp10k' applies log1p(CP10K) "
            "to raw counts from layers['counts'] -- use this for geo_norman_gears, whose .X is raw "
            "integer counts."
        ),
    )
    ap.add_argument(
        "--ping-results",
        default="results",
        help="Parent results directory containing the PING run directories named by --ping-dir-name-template.",
    )
    ap.add_argument("--seeds", default="1,2,3", help="Comma-separated PING seed numbers whose test splits to evaluate on.")
    ap.add_argument(
        "--ping-dir-name-template",
        required=True,
        help=(
            "Directory-name template (under --ping-results) for the PING run to read "
            "gears_split_subgroups.csv from, formatted with {seed} "
            "(e.g. norman_ping_geo_logcp10k/seed{seed})."
        ),
    )
    ap.add_argument("--output-parent", default=None, help="Parent directory for output (default: same as --ping-results).")
    ap.add_argument("--output-prefix", default="norman_scgen", help="Output directory prefix.")
    ap.add_argument("--seed", type=int, default=0, help="scGen training seed.")
    ap.add_argument("--max-epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--n-latent", type=int, default=32)
    ap.add_argument("--hidden-width", type=int, default=128)
    ap.add_argument("--hidden-layers", type=int, default=2)
    ap.add_argument("--dropout-rate", type=float, default=0.1)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    ping_parent = Path(args.ping_results)
    out_parent = Path(args.output_parent) if args.output_parent else ping_parent

    import scgen
    import scvi
    import torch

    rng_seed = args.seed
    np.random.seed(rng_seed)
    torch.manual_seed(rng_seed)
    scvi.settings.seed = rng_seed

    t0 = time.time()

    print(f"Loading {args.adata} ...")
    import scanpy as sc

    adata = sc.read_h5ad(args.adata)
    adata.obs_names_make_unique()
    print(f"  {adata.n_obs} cells x {adata.n_vars} genes")

    if args.normalization == "logcp10k":
        import scipy.sparse as _sp
        if "counts" not in adata.layers:
            raise ValueError("logcp10k requires adata.layers['counts'] (raw integer counts).")
        X_raw = adata.layers["counts"]
        if not _sp.issparse(X_raw):
            X_raw = _sp.csr_matrix(X_raw)
        print(f"Applying log1p(CP10K) normalization to raw counts ({X_raw.shape}) ...")
        adata.X = normalize_matrix(X_raw, "logcp10k", keep_sparse=True)
        print("logcp10k normalization applied.")

    gene_names = adata.var["gene_name"].astype(str).to_numpy() if "gene_name" in adata.var.columns else adata.var_names.astype(str).to_numpy()
    n_genes = len(gene_names)
    gene_id_to_idx = {gid: idx for idx, gid in enumerate(adata.var.index.astype(str).tolist())}

    conds = adata.obs["condition"].astype(str)
    is_ctrl = conds == "ctrl"
    is_single = conds.str.endswith("+ctrl") & ~is_ctrl
    is_double = conds.str.contains(r"\+") & ~conds.str.endswith("+ctrl") & ~is_ctrl

    print(f"  ctrl cells: {int(is_ctrl.sum())}, single-KO cells: {int(is_single.sum())}, double-KO cells: {int(is_double.sum())}")

    # Train scGen on control + single-gene-KO cells only. The VAE never sees
    # any double-KO cells, and single-gene effects use every available single
    # (not restricted to a per-seed train split) -- matching the CIPHER
    # forward baseline's all-singles convention.
    train_mask = (is_ctrl | is_single).to_numpy()
    adata_train = adata[train_mask].copy()
    adata_train.obs_names_make_unique()

    scgen.SCGEN.setup_anndata(adata_train, batch_key="condition")
    model = scgen.SCGEN(
        adata_train,
        n_hidden=args.hidden_width,
        n_latent=args.n_latent,
        n_layers=args.hidden_layers,
        dropout_rate=args.dropout_rate,
        use_batch_norm="both",
        use_layer_norm="none",
    )
    model.train(
        max_epochs=args.max_epochs,
        batch_size=args.batch_size,
        train_size=0.9,
        early_stopping=True,
        early_stopping_patience=max(8, min(20, args.max_epochs)),
        check_val_every_n_epoch=max(1, min(5, args.max_epochs)),
        enable_progress_bar=True,
    )

    latent_train = model.get_latent_representation()
    train_conds = adata_train.obs["condition"].astype(str).to_numpy()
    control_latent_mean = latent_train[train_conds == "ctrl"].mean(axis=0)

    gene_to_delta: dict[str, np.ndarray] = {}
    for cond in sorted(set(train_conds) - {"ctrl"}):
        gene = cond.replace("+ctrl", "")
        mask = train_conds == cond
        gene_to_delta[gene] = latent_train[mask].mean(axis=0) - control_latent_mean
    print(f"  Estimated latent shifts for {len(gene_to_delta)} single-KO genes")

    # Observed response (delta_X) for every condition, computed directly from
    # expression (the same space scGen was trained on), for scoring against.
    X_all = _dense(adata.X).astype(np.float64)
    ctrl_mean_real = X_all[is_ctrl.to_numpy()].mean(axis=0)
    delta_X: dict[str, np.ndarray] = {}
    for cond in conds.unique():
        if cond == "ctrl":
            continue
        mask = (conds == cond).to_numpy()
        delta_X[cond] = X_all[mask].mean(axis=0) - ctrl_mean_real

    t_setup = time.time() - t0
    print(f"  Setup (load + train + deltas) done in {t_setup:.1f}s")

    # Single-KO in-sample reconstruction diagnostic (seed-independent).
    single_ko_rows = []
    for cond in [c for c in delta_X if c.endswith("+ctrl")]:
        gene = cond.replace("+ctrl", "")
        if gene not in gene_to_delta:
            continue
        pred_expr = _decode_latent(model, (control_latent_mean + gene_to_delta[gene])[None, :])[0]
        pred = pred_expr - ctrl_mean_real
        obs = delta_X[cond]
        rn = relative_residual_norm(obs, pred)
        single_ko_rows.append(
            {
                "gene": gene,
                "condition_id": cond,
                "cosine_observed_predicted": cosine(obs, pred),
                "relative_residual_norm": rn,
                "r2": 1.0 - rn**2,
                "rmse": float(np.sqrt(np.mean((pred - obs) ** 2))),
                "observed_norm": float(np.linalg.norm(obs)),
                "predicted_norm": float(np.linalg.norm(pred)),
            }
        )
    out_parent.mkdir(parents=True, exist_ok=True)
    sko_path = out_parent / f"{args.output_prefix}_single_ko_metrics.csv"
    pd.DataFrame(single_ko_rows).to_csv(sko_path, index=False)
    print(f"  Single-KO diagnostic saved -> {sko_path} (n={len(single_ko_rows)})")

    dko_all = list(delta_X.keys() - set(c for c in delta_X if c.endswith("+ctrl")))
    dko_all = [c for c in dko_all if "+" in c and "ctrl" not in c]
    de_index_by_condition = de_indices_by_condition(adata, dko_all, gene_id_to_idx)

    t_pred0 = time.time()
    per_condition = []
    obs_rows, pred_rows = {}, {}
    obs_expr_rows, pred_expr_rows = {}, {}
    for cond in dko_all:
        gene_parts = [g for g in cond.split("+") if g != "ctrl"]
        if len(gene_parts) != 2:
            continue
        gene_a, gene_b = gene_parts
        delta_a = gene_to_delta.get(gene_a)
        delta_b = gene_to_delta.get(gene_b)

        if delta_a is not None and delta_b is not None:
            shift = delta_a + delta_b
        elif delta_a is not None:
            shift = delta_a
        elif delta_b is not None:
            shift = delta_b
        else:
            shift = np.zeros_like(control_latent_mean)

        pred_expr = _decode_latent(model, (control_latent_mean + shift)[None, :])[0]
        pred = pred_expr - ctrl_mean_real
        obs = delta_X[cond]
        observed_mean_expression = ctrl_mean_real + obs

        cos = cosine(obs, pred)
        rn = relative_residual_norm(obs, pred)
        rmse = float(np.sqrt(np.mean((pred - obs) ** 2)))
        per_condition.append(
            {
                "model": "scgen",
                "condition_id": cond,
                "observed_norm": float(np.linalg.norm(obs)),
                "predicted_norm": float(np.linalg.norm(pred)),
                "residual_norm": float(np.linalg.norm(pred - obs)),
                "cosine_observed_predicted": cos,
                "rmse": rmse,
                "relative_residual_norm": rn,
                "condition": cond,
                "n_perturbed_genes": 2,
                "gene_a": gene_a,
                "gene_b": gene_b,
                "n_missing_singles": int(delta_a is None) + int(delta_b is None),
            }
        )
        obs_rows[cond] = obs
        pred_rows[cond] = pred
        obs_expr_rows[cond] = observed_mean_expression
        pred_expr_rows[cond] = pred_expr
    t_pred = time.time() - t_pred0
    print(f"  Scored {len(per_condition)} double-KO conditions in {t_pred:.1f}s")

    for seed in seeds:
        ping_dir = ping_parent / args.ping_dir_name_template.format(seed=seed)
        out_dir = out_parent / f"{args.output_prefix}/seed{seed}"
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
        test_split = split_df[split_df["split_family"] == "test"]
        test_conds = set(test_split["condition"].tolist())
        subgroup_map = test_split.set_index("condition")["subgroup"].to_dict() if "subgroup" in test_split.columns else {}

        conditions = [row["condition"] for row in per_condition]
        obs_arr = np.stack([obs_rows[c] for c in conditions])
        pred_arr = np.stack([pred_rows[c] for c in conditions])
        extra_df = pd.DataFrame([
            {
                "condition_id": row["condition"],
                "model": row["model"],
                "condition": row["condition"],
                "n_perturbed_genes": row["n_perturbed_genes"],
                "gene_a": row["gene_a"],
                "gene_b": row["gene_b"],
                "n_missing_singles": row["n_missing_singles"],
                "split": "test" if row["condition"] in test_conds else "train",
            }
            for row in per_condition
        ])
        per_cond_df = metrics_frame(conditions, obs_arr, pred_arr, extra_columns=extra_df)
        per_cond_df.to_csv(out_dir / "prediction_metrics_by_condition.csv", index=False)
        seed_rows = per_cond_df.to_dict("records")

        pd.DataFrame(obs_rows, index=gene_names).T.to_csv(out_dir / "observed_response.csv")
        pd.DataFrame(pred_rows, index=gene_names).T.to_csv(out_dir / "predicted_response.csv")

        rng = np.random.default_rng(seed)
        cond_idx = {c: i for i, c in enumerate(conditions)}
        split_map = dict(zip(extra_df["condition_id"], extra_df["split"]))
        test_conds_list = [c for c in conditions if split_map[c] == "test"]
        summary_rows = []
        for label, conds in [("test", test_conds_list), ("all_eval", conditions)]:
            if not conds:
                continue
            idx = [cond_idx[c] for c in conds]
            metrics_sub = per_cond_df[per_cond_df["condition_id"].isin(conds)]
            s = summarize_metric_table(metrics_sub, obs_arr[idx], pred_arr[idx], rng=rng)
            s["model"] = "scgen"
            s["stratum"] = label
            summary_rows.append(s)
        pd.DataFrame(summary_rows).to_csv(out_dir / "prediction_metrics_summary.csv", index=False)
        test_rows_list = [r for r in seed_rows if r["split"] == "test"]

        # GEARS-style expression-space metrics (MSE / Top-20 DE MSE / Pearson /
        # Top-20 DE Pearson), matching PING's and GEARS's own reported table
        # columns rather than the cosine/relative-residual-norm metrics above.
        gears_expr_rows = [
            gears_condition_metrics(
                model="scgen",
                target="gene_space",
                condition=row["condition"],
                split=row["split"],
                subgroup=subgroup_map.get(row["condition"], ""),
                n_perturbed_genes=sum(g != "ctrl" for g in row["condition"].split("+")),
                predicted_mean=pred_expr_rows[row["condition"]],
                observed_mean=obs_expr_rows[row["condition"]],
                control_mean=ctrl_mean_real,
                de_indices=de_index_by_condition.get(row["condition"], {}),
            )
            for row in seed_rows
        ]
        pd.DataFrame(gears_expr_rows).to_csv(out_dir / "gears_style_expression_metrics_by_condition.csv", index=False)
        gears_expr_summary = summarize_gears_metrics(pd.DataFrame(gears_expr_rows))
        gears_expr_summary.to_csv(out_dir / "gears_style_expression_metrics_summary.csv", index=False)

        with open(out_dir / "timing.json", "w") as f:
            json.dump({"wall_seconds": t_setup + t_pred}, f)

        print(f"  Saved to {out_dir}/")
        if test_rows_list and summary_rows:
            s = summary_rows[0]
            print(f"  Test cosine: {s['mean_cosine']:.4f}  rel-norm: {s['mean_relative_residual_norm']:.4f}  R2: {s['global_r2']:.4f}")
            test_expr_row = gears_expr_summary.loc[gears_expr_summary["stratum"] == "test"]
            if not test_expr_row.empty:
                r = test_expr_row.iloc[0]
                print(f"  Test MSE: {r['mse']:.5f}  Top-20 DE MSE: {r.get('mse_top20_de', float('nan')):.4f}  Pearson: {r['pearson']:.4f}  Top-20 DE Pearson: {r.get('pearson_top20_de', float('nan')):.4f}")

    print(f"\nTotal wall time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
