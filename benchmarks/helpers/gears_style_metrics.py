"""GEARS-style expression-space metrics (MSE and Pearson over all genes and over each condition's top-20 DE genes).

These are the secondary, same-space-only metrics of the K562 benchmarks, reported the way the Perturb-seq literature
does; cross-method ranking uses the scale-invariant metrics of ``ping.metrics`` instead. One implementation for PING,
the additive baseline, the GEARS retrains and scGen. Pearson is ``ping.metrics.pearson`` (0 for a constant vector).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ping.metrics import pearson

DE_KEYS = (
    ("rank_genes_groups_cov_all", "de"),
    ("top_non_zero_de_20", "de_non_zero"),
    ("top_non_dropout_de_20", "de_non_dropout"),
)


def normalized_mse_to_control(predicted: np.ndarray, observed: np.ndarray, control: np.ndarray) -> float:
    numerator = float(np.mean(np.square(predicted - observed)))
    denominator = float(np.mean(np.square(control - observed)))
    if denominator <= 0:
        return float("nan")
    return numerator / denominator


def index_gene_ids(gene_ids: list[str], gene_id_to_idx: dict[str, int]) -> list[int]:
    return [gene_id_to_idx[str(gene_id)] for gene_id in gene_ids if str(gene_id) in gene_id_to_idx]


def de_indices_by_condition(
    adata,
    conditions: list[str],
    gene_id_to_idx: dict[str, int] | None = None,
) -> dict[str, dict[str, list[int]]]:
    """Column positions of each condition's top-20 DE gene lists (GEARS's ``adata.uns`` entries, keyed by
    ``condition_name``): ``de`` (first 20 of the ranked list), ``de_non_zero`` and ``de_non_dropout``."""
    if gene_id_to_idx is None:
        gene_id_to_idx = {gene_id: idx for idx, gene_id in enumerate(adata.var.index.astype(str).tolist())}
    condition_name_by_condition = (
        adata.obs[["condition", "condition_name"]]
        .drop_duplicates()
        .astype(str)
        .set_index("condition")["condition_name"]
        .to_dict()
    )
    out: dict[str, dict[str, list[int]]] = {}
    for condition in conditions:
        if condition == "ctrl":
            continue
        condition_name = condition_name_by_condition.get(condition)
        if condition_name is None:
            continue
        entry: dict[str, list[int]] = {}
        for uns_key, label in DE_KEYS:
            if uns_key in adata.uns and condition_name in adata.uns[uns_key]:
                ids = list(adata.uns[uns_key][condition_name])
                if uns_key == "rank_genes_groups_cov_all":
                    ids = ids[:20]
                entry[label] = index_gene_ids(ids, gene_id_to_idx)
        out[condition] = entry
    return out


def gears_condition_metrics(
    *,
    model: str,
    target: str,
    condition: str,
    split: str,
    subgroup: str,
    n_perturbed_genes: int,
    predicted_mean: np.ndarray,
    observed_mean: np.ndarray,
    control_mean: np.ndarray,
    de_indices: dict[str, list[int]],
) -> dict[str, float | int | str]:
    pred_delta = predicted_mean - control_mean
    obs_delta = observed_mean - control_mean
    row: dict[str, float | int | str] = {
        "model": model,
        "target": target,
        "condition": condition,
        "split": split,
        "gears_subgroup": subgroup,
        "n_perturbed_genes": int(n_perturbed_genes),
        "mse": float(np.mean(np.square(predicted_mean - observed_mean))),
        "mse_delta": float(np.mean(np.square(pred_delta - obs_delta))),
        "normalized_mse": normalized_mse_to_control(predicted_mean, observed_mean, control_mean),
        "pearson": pearson(predicted_mean, observed_mean),
        "pearson_delta": pearson(pred_delta, obs_delta),
    }
    for label, idx in de_indices.items():
        if not idx:
            continue
        pred_sub = predicted_mean[idx]
        obs_sub = observed_mean[idx]
        ctrl_sub = control_mean[idx]
        pred_delta_sub = pred_sub - ctrl_sub
        obs_delta_sub = obs_sub - ctrl_sub
        direction_gap = np.abs(np.sign(pred_delta_sub) - np.sign(obs_delta_sub))
        prefix = f"top20_{label}"
        row[f"mse_{prefix}"] = float(np.mean(np.square(pred_sub - obs_sub)))
        row[f"mse_delta_{prefix}"] = float(np.mean(np.square(pred_delta_sub - obs_delta_sub)))
        row[f"normalized_mse_{prefix}"] = normalized_mse_to_control(pred_sub, obs_sub, ctrl_sub)
        row[f"pearson_{prefix}"] = pearson(pred_sub, obs_sub)
        row[f"pearson_delta_{prefix}"] = pearson(pred_delta_sub, obs_delta_sub)
        row[f"frac_correct_direction_{prefix}"] = float(np.mean(direction_gap == 0))
        row[f"frac_opposite_direction_{prefix}"] = float(np.mean(direction_gap == 2))
        row[f"frac_zero_one_direction_{prefix}"] = float(np.mean(direction_gap == 1))
    return row


def summarize_gears_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    """Mean of every metric per (model, target) over each stratum: all scored conditions, the test and validation
    splits, test singles and pairs, and each GEARS subgroup."""
    metrics = metrics.reset_index(drop=True)
    numeric_columns = [
        column
        for column in metrics.columns
        if column not in {"model", "target", "condition", "split", "gears_subgroup"}
        and pd.api.types.is_numeric_dtype(metrics[column])
    ]
    rows = []
    strata = {
        "all_eval": np.ones(len(metrics), dtype=bool),
        "test": metrics["split"].to_numpy() == "test",
        "val": metrics["split"].to_numpy() == "val",
        "test_single": (metrics["split"].to_numpy() == "test") & (metrics["n_perturbed_genes"].to_numpy() == 1),
        "test_pair": (metrics["split"].to_numpy() == "test") & (metrics["n_perturbed_genes"].to_numpy() == 2),
    }
    for subgroup in sorted(s for s in metrics["gears_subgroup"].astype(str).unique() if s and not s.startswith("val_")):
        strata[subgroup] = metrics["gears_subgroup"].astype(str).to_numpy() == subgroup
    for (model, target), group in metrics.groupby(["model", "target"], observed=False):
        for stratum, mask_all in strata.items():
            mask = mask_all[group.index.to_numpy()]
            if not np.any(mask):
                continue
            subset = group.loc[mask]
            row: dict[str, float | int | str] = {
                "model": model,
                "target": target,
                "stratum": stratum,
                "n_conditions": int(len(subset)),
            }
            for column in numeric_columns:
                if column == "n_perturbed_genes":
                    continue
                row[column] = float(subset[column].mean(skipna=True))
            rows.append(row)
    return pd.DataFrame(rows)
