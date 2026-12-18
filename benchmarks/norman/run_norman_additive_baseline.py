#!/usr/bin/env python3
"""Score simple additive perturbation baselines on the matched Norman split."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc

from ping.predict.reporting import metrics_frame, summarize_metric_table

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "helpers"))
from gears_style_metrics import de_indices_by_condition, gears_condition_metrics, summarize_gears_metrics  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Ahlmann-Eltze style additive baselines on Norman.")
    parser.add_argument("--ping-dir", required=True)
    parser.add_argument("--adata", default="data/geo_norman_gears/norman/perturb_processed.h5ad")
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def row_genes(row: pd.Series) -> tuple[str, ...]:
    genes = []
    for column in ("gene_a", "gene_b"):
        value = row.get(column)
        if isinstance(value, str) and value:
            genes.append(value)
    return tuple(genes)


def weighted_single_effects(
    condition_summary: pd.DataFrame,
    condition_means: pd.DataFrame,
    control_mean: np.ndarray,
    split_mode: str,
    responses: pd.DataFrame | None = None,
) -> dict[str, np.ndarray]:
    """Per-gene single effect: mean expression minus the pooled control mean, or the condition's row of
    ``responses`` (the PING run's control-relative responses) when given."""
    singles = condition_summary.loc[condition_summary["n_perturbed_genes"] == 1].copy()
    if split_mode == "train":
        singles = singles.loc[singles["split"] == "train"]
    elif split_mode != "all":
        raise ValueError(f"Unknown split mode: {split_mode}")

    effects: dict[str, list[tuple[float, np.ndarray]]] = {}
    for _, row in singles.iterrows():
        genes = row_genes(row)
        if len(genes) != 1:
            continue
        condition = str(row["condition"])
        weight = float(row["n_cells"])
        if responses is None:
            effect = condition_means.loc[condition].to_numpy(dtype=float) - control_mean
        else:
            effect = responses.loc[condition].to_numpy(dtype=float)
        effects.setdefault(genes[0], []).append((weight, effect))

    averaged = {}
    for gene, weighted_effects in effects.items():
        weights = np.array([w for w, _ in weighted_effects], dtype=float)
        matrix = np.vstack([effect for _, effect in weighted_effects])
        averaged[gene] = np.average(matrix, axis=0, weights=weights)
    return averaged


def additive_prediction(
    genes: tuple[str, ...],
    single_effects: dict[str, np.ndarray],
    control_mean: np.ndarray,
) -> np.ndarray:
    effect = np.zeros_like(control_mean)
    for gene in genes:
        if gene in single_effects:
            effect += single_effects[gene]
    return control_mean + effect



def score_baseline(
    *,
    name: str,
    source: str,
    condition_summary: pd.DataFrame,
    condition_means: pd.DataFrame,
    control_mean: np.ndarray,
    single_effects: dict[str, np.ndarray],
    responses: pd.DataFrame,
    single_responses: dict[str, np.ndarray],
    de_index_by_condition: dict[str, dict[str, list[int]]],
    out_dir: Path,
    write_standard_schema: bool = False,
) -> pd.DataFrame:
    rows = []
    predicted_rows = []
    observed_rows = []
    split_by_condition = {}
    eval_summary = condition_summary.loc[condition_summary["split"].isin(["val", "test"])].copy()
    for _, row in eval_summary.iterrows():
        condition = str(row["condition"])
        genes = row_genes(row)
        predicted = additive_prediction(genes, single_effects, control_mean)
        observed = condition_means.loc[condition].to_numpy(dtype=float)
        predicted_rows.append(predicted)
        observed_rows.append(observed)
        split_by_condition[condition] = str(row["split"])
        rows.append(
            gears_condition_metrics(
                model=name,
                target=source,
                condition=condition,
                split=str(row["split"]),
                subgroup="" if pd.isna(row["gears_subgroup"]) else str(row["gears_subgroup"]),
                n_perturbed_genes=int(row["n_perturbed_genes"]),
                predicted_mean=predicted,
                observed_mean=observed,
                control_mean=control_mean,
                de_indices=de_index_by_condition.get(condition, {}),
            )
        )

    condition_ids = eval_summary["condition"].astype(str).tolist()
    pd.DataFrame(predicted_rows, index=condition_ids, columns=condition_means.columns).to_csv(
        out_dir / f"predicted_mean_expression_{source}_{name}.csv"
    )
    pd.DataFrame(observed_rows, index=condition_ids, columns=condition_means.columns).to_csv(
        out_dir / f"observed_mean_expression_{source}_{name}.csv"
    )

    # Control-relative-response cosine/RRMSE, computed for BOTH baselines.
    # Written to the canonical, unsuffixed filenames (observed_response.csv
    # etc.) only for the write_standard_schema variant; the other variant
    # gets name-suffixed files.
    # In response space both sides are the PING run's control-relative responses (each condition against the
    # control cells of its own batches): observed, and the sum of the genes' single responses.
    zero = np.zeros(responses.shape[1])
    obs_resp = responses.loc[condition_ids].to_numpy(dtype=float)
    pred_resp = np.vstack([
        sum((single_responses[g] for g in row_genes(row) if g in single_responses), zero.copy())
        for _, row in eval_summary.iterrows()
    ])
    suffix = "" if write_standard_schema else f"_{name}"
    pd.DataFrame(obs_resp, index=condition_ids, columns=condition_means.columns).to_csv(
        out_dir / f"observed_response{suffix}.csv"
    )
    pd.DataFrame(pred_resp, index=condition_ids, columns=condition_means.columns).to_csv(
        out_dir / f"predicted_response{suffix}.csv"
    )
    # One summary row per stratum, matching run_gears_norman_ping.py's
    # all_eval/test/val/test_single/test_pair/combo_seen* rows (the
    # convention every Norman/GSE146194 method's
    # prediction_metrics_summary.csv follows), not one aggregate over the
    # whole val+test, singles+pairs pool.
    extra_df = eval_summary.reset_index(drop=True)[
        ["condition", "split", "n_perturbed_genes", "gears_subgroup"]
    ].rename(columns={"condition": "condition_id"})
    extra_df.insert(1, "model", name)
    per_cond_df = metrics_frame(condition_ids, obs_resp, pred_resp, extra_columns=extra_df)
    per_cond_df.to_csv(out_dir / f"prediction_metrics_by_condition{suffix}.csv", index=False)

    rng = np.random.default_rng(0)
    split_arr = extra_df["split"].to_numpy()
    n_pert_arr = extra_df["n_perturbed_genes"].to_numpy()
    summary_rows = []
    for label, mask in {
        "all_eval": np.ones(len(extra_df), dtype=bool),
        "test": split_arr == "test",
        "val": split_arr == "val",
        "test_single": (split_arr == "test") & (n_pert_arr == 1),
        "test_pair": (split_arr == "test") & (n_pert_arr == 2),
    }.items():
        if np.any(mask):
            row = summarize_metric_table(per_cond_df.loc[mask], obs_resp[mask], pred_resp[mask], rng=rng)
            row["model"] = name
            row["stratum"] = label
            summary_rows.append(row)
    for subgroup, group in extra_df.groupby("gears_subgroup", observed=False):
        subgroup = str(subgroup)
        if not subgroup or subgroup.startswith("val_"):
            continue
        idx = group.index.to_numpy()
        row = summarize_metric_table(per_cond_df.iloc[idx], obs_resp[idx], pred_resp[idx], rng=rng)
        row["model"] = name
        row["stratum"] = subgroup
        summary_rows.append(row)
    pd.DataFrame(summary_rows).to_csv(out_dir / f"prediction_metrics_summary{suffix}.csv", index=False)

    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    start = time.time()
    ping_dir = Path(args.ping_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    condition_summary = pd.read_csv(ping_dir / "condition_summary.csv").fillna("")
    condition_means = pd.read_csv(ping_dir / "condition_means.csv", index_col=0)
    if "ctrl" not in condition_means.index:
        raise ValueError("condition_means.csv must contain ctrl")
    control_mean = condition_means.loc["ctrl"].to_numpy(dtype=float)
    gene_names = condition_means.columns.astype(str).tolist()
    responses = pd.read_csv(ping_dir / "relative_response_raw.csv", index_col=0)[condition_means.columns]

    adata = sc.read_h5ad(args.adata, backed="r")
    de_index_by_condition = de_indices_by_condition(adata, condition_summary["condition"].astype(str).tolist())

    baselines = {
        "additive_train_singles": weighted_single_effects(condition_summary, condition_means, control_mean, "train"),
        "additive_all_singles": weighted_single_effects(condition_summary, condition_means, control_mean, "all"),
    }

    metric_tables = []
    for name, single_effects in baselines.items():
        source = "train_singles" if name == "additive_train_singles" else "all_singles"
        metrics = score_baseline(
            name=name,
            source=source,
            condition_summary=condition_summary,
            condition_means=condition_means,
            control_mean=control_mean,
            single_effects=single_effects,
            responses=responses,
            single_responses=weighted_single_effects(
                condition_summary, condition_means, control_mean, "train" if source == "train_singles" else "all",
                responses=responses),
            de_index_by_condition=de_index_by_condition,
            out_dir=out_dir,
            # Standard-schema files (observed_response.csv etc.) are written
            # only for the strict train-singles variant -- the fair,
            # matched-information baseline every other method's case-study
            # panel should be compared against (all_singles discloses
            # held-out single responses, not a fair comparison).
            write_standard_schema=(name == "additive_train_singles"),
        )
        metric_tables.append(metrics)

    metrics_all = pd.concat(metric_tables, ignore_index=True)
    summary = summarize_gears_metrics(metrics_all)
    metrics_all.to_csv(out_dir / "additive_gears_style_metrics_by_condition.csv", index=False)
    summary.to_csv(out_dir / "additive_gears_style_metrics_summary.csv", index=False)

    details = {
        "method": "Ahlmann-Eltze style additive baselines",
        "formula": "y_hat(A+B) = y(A) + y(B) - y(control)",
        "strict_train_singles": (
            "Uses only single-gene perturbation means assigned to the GEARS training split; "
            "missing unseen single components contribute zero response."
        ),
        "all_singles": (
            "Uses all observed single-gene perturbation means, matching the double-perturbation "
            "setup in Ahlmann-Eltze et al. where all singles are in training; this discloses "
            "held-out single test responses under the GEARS simulation split and is not a fair "
            "comparison to methods trained under that split's strict train/test separation."
        ),
        "ping_dir": str(ping_dir),
        "adata": args.adata,
        "n_conditions": int(len(condition_summary)),
        "n_genes": int(len(gene_names)),
        "elapsed_seconds": time.time() - start,
    }
    with open(out_dir / "summary.json", "w") as handle:
        json.dump(details, handle, indent=2)

    print(summary.to_string(index=False))
    print(json.dumps(details, indent=2))


if __name__ == "__main__":
    main()
