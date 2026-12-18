#!/usr/bin/env python3
"""Norman all-singles variants of the PING genetic-perturbation predictor.

Reuses the condition means/responses/kernels already computed by
``run_gears_norman_ping.py`` for a given seed (read from its output directory)
and scores the genetic All-pairs setting's PING variants, holding the
evaluation set fixed at the standard GEARS split's held-out
double-perturbation test conditions.

With no training pairs, PING's pair model reduces to the sum of the two genes' single effects
(``ping.predict.naive_pair_prediction``), scored here in its two calibrations:

  * "PING (EB, all-pairs)" (``naive_sum_eb`` variant, model ``naive_sum``, eb target): EB-shrunk single effects,
    summed unscaled.
  * "PING (Moment, all-pairs)" (``naive_sum_scaled`` variant and model, raw target): raw single effects summed, then
    moment-scale corrected.

EB shrinkage and moment scaling correct the same magnitude inflation, so they are never combined (Methods). Under
the standard split a withheld test/val single would be leakage; full single-gene disclosure is the premise of the
all-singles setting, so this script draws its single effects from every single-gene condition regardless of split.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc

from ping.predict import (
    metrics_frame,
    naive_pair_prediction,
    top_residual_programs,
)

from run_gears_norman_ping import summarize_metrics
from ping.shrinkage import normal_normal_shrinkage
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "helpers"))
from gears_style_metrics import de_indices_by_condition, gears_condition_metrics  # noqa: E402


def run_naive_sum_all_singles(
    target_name: str,
    y: np.ndarray,
    condition_summary: pd.DataFrame,
    condition_means: np.ndarray,
    control_mean: np.ndarray,
    de_index_by_condition: dict[str, dict[str, list[int]]],
    gene_names: list[str],
    eval_idx: np.ndarray,
    out_dir: Path,
    top_n: int,
    precision: np.ndarray,
    apply_moment_scale: bool = True,
    y_eval: np.ndarray | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Zero-shot naive-sum prediction drawing single-gene effects from every
    disclosed single-gene condition (any split) -- see this module's
    docstring. Evaluated on the fixed eval_idx (standard-split held-out test
    doubles), for a like-for-like comparison in Supplemental Table S8.

    `apply_moment_scale` (default True, "PING (Moment, all-pairs)", raw
    target) selects the moment-scale-corrected sum; set False (with
    target_name="eb", "PING (EB, all-pairs)") for the EB-shrunk, unscaled
    counterpart -- the two are mutually exclusive per the EB-vs-moment-
    scaling axis (Methods), never combined.
    """
    model = "naive_sum_scaled" if apply_moment_scale else "naive_sum"
    single_mask = condition_summary["n_perturbed_genes"].to_numpy() == 1
    single_meta = condition_summary.loc[single_mask]
    single_effects = pd.DataFrame(y[single_mask], index=single_meta["gene_a"].to_numpy(), columns=gene_names)

    eval_meta = condition_summary.iloc[eval_idx]
    pairs = pd.DataFrame({
        "pair_id": eval_meta["condition"].to_numpy(),
        "entity_a": eval_meta["gene_a"].to_numpy(),
        "entity_b": eval_meta["gene_b"].to_numpy(),
    })
    predicted_df, scale_details = naive_pair_prediction(single_effects, pairs, precision,
                                                        apply_moment_scale=apply_moment_scale)
    scale = scale_details["moment_scale"]
    (out_dir / f"moment_scale_{target_name}_{model}.json").write_text(json.dumps(scale_details, indent=2) + "\n")
    print(f"  [{model}] {target_name}: scale={scale:.4f} (applied={apply_moment_scale}) "
          f"(n_single={len(single_effects)}, n_eval_scored={len(predicted_df)})")

    empty_cols = ["model", "target", "condition"]
    if predicted_df.empty:
        return pd.DataFrame(columns=empty_cols), pd.DataFrame(columns=empty_cols), pd.DataFrame(columns=empty_cols)

    condition_ids = predicted_df.index.tolist()
    cond_to_row = {c: i for i, c in enumerate(condition_summary["condition"])}
    score_idx = np.array([cond_to_row[c] for c in condition_ids])
    meta = condition_summary.iloc[score_idx].reset_index(drop=True).copy()
    meta["condition_id"] = meta["condition"].astype(str)
    # `y_eval`: the observed response every prediction is SCORED against.
    # Always the raw (unshrunk) control-relative response in the reported
    # benchmarks, whatever `y` (the training target: raw or EB-shrunk) is, so
    # PING (EB) and every other method share one ground truth (an EB-shrunk
    # truth is ~3% smaller in norm than the raw one the projected baselines
    # are scored against). Defaults to `y`.
    observed = (y if y_eval is None else y_eval)[score_idx]
    predicted = predicted_df.to_numpy(dtype=float)
    observed_expression = condition_means[score_idx]
    predicted_expression = predicted + control_mean.reshape(1, -1)
    metrics = metrics_frame(condition_ids, observed, predicted, meta)
    metrics.insert(0, "target", target_name)
    metrics.insert(0, "model", model)

    rows = []
    for label, mask in {
        "all_eval": np.ones(len(score_idx), dtype=bool),
        "test": meta["split"].to_numpy() == "test",
        "val": meta["split"].to_numpy() == "val",
        "test_pair": (meta["split"].to_numpy() == "test") & (meta["n_perturbed_genes"].to_numpy() == 2),
    }.items():
        if np.any(mask):
            rows.append({"model": model, "target": target_name, "stratum": label, **summarize_metrics(metrics.loc[mask], observed[mask], predicted[mask])})
    for subgroup, group in meta.groupby("gears_subgroup", observed=False):
        if subgroup and subgroup.startswith("val_"):
            continue
        if subgroup:
            idx = group.index.to_numpy()
            rows.append(
                {
                    "model": model,
                    "target": target_name,
                    "stratum": subgroup,
                    **summarize_metrics(metrics.iloc[idx], observed[idx], predicted[idx]),
                }
            )
    summary = pd.DataFrame(rows)

    safe = f"{target_name}_{model}"
    pd.DataFrame(observed, index=condition_ids, columns=gene_names).to_csv(out_dir / f"observed_response_{safe}.csv")
    pd.DataFrame(predicted, index=condition_ids, columns=gene_names).to_csv(out_dir / f"predicted_response_{safe}.csv")
    pd.DataFrame(observed - predicted, index=condition_ids, columns=gene_names).to_csv(
        out_dir / f"prediction_residual_response_{safe}.csv"
    )
    pd.DataFrame(observed_expression, index=condition_ids, columns=gene_names).to_csv(
        out_dir / f"observed_mean_expression_{safe}.csv"
    )
    pd.DataFrame(predicted_expression, index=condition_ids, columns=gene_names).to_csv(
        out_dir / f"predicted_mean_expression_{safe}.csv"
    )
    gears_rows = []
    for local_idx, condition in enumerate(condition_ids):
        meta_row = meta.iloc[local_idx]
        gears_rows.append(
            gears_condition_metrics(
                model=model,
                target=target_name,
                condition=condition,
                split=str(meta_row["split"]),
                subgroup=str(meta_row["gears_subgroup"]),
                n_perturbed_genes=int(meta_row["n_perturbed_genes"]),
                predicted_mean=predicted_expression[local_idx],
                observed_mean=observed_expression[local_idx],
                control_mean=control_mean,
                de_indices=de_index_by_condition.get(condition, {}),
            )
        )
    gears_metrics = pd.DataFrame(gears_rows)
    top_residual_programs(condition_ids, gene_names, observed, predicted, top_n).to_csv(
        out_dir / f"top_prediction_residual_genes_{safe}.csv",
        index=False,
    )
    return metrics, summary, gears_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ping-dir",
        required=True,
        help="Existing run_gears_norman_ping.py output directory to reuse means/responses/kernels from.",
    )
    parser.add_argument("--adata", default="data/geo_norman_gears/norman/perturb_processed.h5ad")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--top-n", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ping_dir = Path(args.ping_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    condition_summary = pd.read_csv(ping_dir / "condition_summary.csv").fillna("")
    condition_means_df = pd.read_csv(ping_dir / "condition_means.csv", index_col=0)
    raw_df = pd.read_csv(ping_dir / "relative_response_raw.csv", index_col=0)
    # For the "PING (EB, all-pairs)" variant below: EB-shrunk single
    # effects, summed unscaled.
    sampling_var_df = pd.read_csv(ping_dir / "response_sampling_variance.csv", index_col=0)
    condition_order = condition_summary["condition"].astype(str).tolist()
    condition_means_df = condition_means_df.reindex(condition_order)
    raw_df = raw_df.reindex(condition_order)
    sampling_var_df = sampling_var_df.reindex(condition_order)
    gene_names = condition_means_df.columns.astype(str).tolist()
    means = condition_means_df.to_numpy(dtype=float)
    raw = raw_df.to_numpy(dtype=float)
    # every single-gene response is disclosed in this regime, so the shrinkage prior is estimated over all of them
    # (the standard-split run's own shrunk responses use the train-split singles only)
    single_rows = np.flatnonzero(condition_summary["n_perturbed_genes"].to_numpy() == 1)
    eb, _, _ = normal_normal_shrinkage(raw, sampling_var_df.to_numpy(dtype=float), prior_rows=single_rows)
    control_idx = condition_order.index("ctrl")
    control_mean = means[control_idx]
    # The pooled Gaussian model's precision, estimated by the program-space run from the same cells: the metric of
    # the moment scale (PING (Moment), the pair model's retention factor from single responses alone).
    precision = pd.read_csv(ping_dir / "precision.csv", index_col=0).reindex(index=gene_names, columns=gene_names)
    if precision.isna().any().any():
        raise ValueError(f"{ping_dir}/precision.csv does not cover the response columns (gene-space --ping-dir?)")
    precision = precision.to_numpy(dtype=float)

    n_perturbed = condition_summary["n_perturbed_genes"].to_numpy()
    split = condition_summary["split"].to_numpy()

    # Fixed evaluation set for every variant: the standard GEARS split's
    # held-out double-perturbation test conditions.
    eval_idx = np.flatnonzero((split == "test") & (n_perturbed == 2))

    adata = sc.read_h5ad(args.adata, backed="r")
    # de_indices_by_condition maps DE gene symbols to positions in --adata's own gene
    # space, then those positions are used to index the response arrays
    # (gene_names' columns). That's only valid when the response space is
    # actually genes drawn from --adata -- e.g. when --ping-dir is a
    # program-space PING run, gene_names are program IDs (P001..P100) with no
    # relationship to --adata's gene positions, and indexing would silently
    # read the wrong response columns or raise IndexError once a DE gene's
    # position exceeds the response width. Skip DE-index computation (DE
    # metric columns come out empty, same as run_gears_norman_ping.py's own
    # graceful behavior when a response space lacks DE annotations) rather
    # than mismatch index spaces.
    response_is_gene_space = bool(set(gene_names) & set(adata.var_names.astype(str)))
    de_index_by_condition = de_indices_by_condition(adata, condition_order) if response_is_gene_space else {}

    target_arrays = {"raw": raw, "eb": eb}
    n_naive_sum_singles = int(np.sum(n_perturbed == 1))
    # (variant, model, training target, moment-scaled): PING (EB, all-pairs) and PING (Moment, all-pairs)
    runs = [("naive_sum_eb", "naive_sum", "eb", False), ("naive_sum_scaled", "naive_sum_scaled", "raw", True)]

    metric_tables = []
    summary_tables = []
    gears_metric_tables = []
    computed_variant_models: list[tuple[str, str]] = []
    for variant_name, model, target_name, apply_moment_scale in runs:
        metrics, summary, gears_metrics = run_naive_sum_all_singles(
            target_name=target_name,
            y=target_arrays[target_name],
            y_eval=target_arrays["raw"],
            condition_summary=condition_summary,
            condition_means=means,
            control_mean=control_mean,
            de_index_by_condition=de_index_by_condition,
            gene_names=gene_names,
            eval_idx=eval_idx,
            out_dir=out_dir,
            top_n=args.top_n,
            precision=precision,
            apply_moment_scale=apply_moment_scale,
        )
        metrics.insert(0, "variant", variant_name)
        summary.insert(0, "variant", variant_name)
        gears_metrics.insert(0, "variant", variant_name)
        metric_tables.append(metrics)
        summary_tables.append(summary)
        gears_metric_tables.append(gears_metrics)
        computed_variant_models.append((variant_name, model))
        print(f"{variant_name}: model={model}, n_scored={len(metrics)}")

    metrics_all = pd.concat(metric_tables, ignore_index=True)
    summary_all = pd.concat(summary_tables, ignore_index=True)
    gears_metrics_all = pd.concat(gears_metric_tables, ignore_index=True)
    metrics_all.to_csv(out_dir / "prediction_metrics_by_condition.csv", index=False)
    summary_all.to_csv(out_dir / "prediction_metrics_summary.csv", index=False)
    gears_metrics_all.to_csv(out_dir / "gears_style_expression_metrics_by_condition.csv", index=False)

    # Top-20-DE-gene metrics are undefined without a gene-space response (there
    # is no "top-20 differentially-expressed program" concept), so this
    # summary is only written when DE indices were actually computed above.
    if response_is_gene_space:
        all_singles_summary_rows = []
        for variant_name, model_name in computed_variant_models:
            subset = gears_metrics_all[
                (gears_metrics_all["variant"] == variant_name) & (gears_metrics_all["model"] == model_name)
            ]
            all_singles_summary_rows.append(
                {
                    "variant": variant_name,
                    "model": model_name,
                    "n_conditions": int(len(subset)),
                    "mse_top20_de": float(subset["mse_top20_de"].mean()),
                    "pearson_top20_de": float(subset["pearson_top20_de"].mean()),
                }
            )
        all_singles_summary = pd.DataFrame(all_singles_summary_rows)
        all_singles_summary.to_csv(out_dir / "all_singles_top20_de_summary.csv", index=False)

    variants_meta = {variant_name: {"models": [model_name], "n_train_conditions": n_naive_sum_singles}
                     for variant_name, model_name in computed_variant_models}

    details = {
        "method": "PING all-singles variants (Supplemental Table S8)",
        "ping_dir": str(ping_dir),
        "adata": args.adata,
        "eval_set": "standard GEARS split test doubles (n_perturbed_genes == 2, split == test)",
        "n_eval_conditions": int(len(eval_idx)),
        "variants": variants_meta,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    with open(out_dir / "summary.json", "w") as handle:
        json.dump(details, handle, indent=2)

    if response_is_gene_space:
        print(all_singles_summary.to_string(index=False))
    print(json.dumps(details, indent=2))


if __name__ == "__main__":
    main()
