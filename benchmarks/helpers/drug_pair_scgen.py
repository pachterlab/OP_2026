#!/usr/bin/env python3
"""Shared scGen drug-pair prediction benchmark implementation.

Called by ``benchmarks/pbmc/run_scgen_pbmc_drug_panel.py``.

Mirrors the CPA runner (``drug_pair_cpa.py``) but uses scGen latent
arithmetic: single-drug latent shifts are estimated from matched
single-drug and control cells, held-out pair cells are predicted by
adding the two drug shifts to matched control-cell latent states, and
predictions are decoded back to program-score space before
condition-level response scoring.

`elapsed_seconds` timing is always written to `summary.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pbmc"))
from pbmc_utils import clean_json, standardize_train_features
from drug_pair_cpa import (
    CONTROL_PERTURBATION,
    choose_condition_cells,
    cell_matched_response,
    dense,
    matched_control_indices,
    metrics_frame,
    sanitize_drug,
    summarize_metrics,
    top_residual_programs,
)


def perturbation_label(row: pd.Series, args: argparse.Namespace) -> str:
    role = str(row[args.panel_role_col])
    if role == "control":
        return CONTROL_PERTURBATION
    if role == "single":
        return sanitize_drug(row[args.drug_a_col])
    if role == "pair":
        return f"{sanitize_drug(row[args.drug_a_col])}+{sanitize_drug(row[args.drug_b_col])}"
    raise ValueError(f"Unexpected panel role: {role!r}")


def assign_splits(adata: ad.AnnData, args: argparse.Namespace, heldout_pairs: set[str]) -> None:
    split = np.full(adata.n_obs, "train", dtype=object)
    pair_mask = adata.obs[args.condition_col].astype(str).isin(heldout_pairs).to_numpy()
    split[pair_mask] = "ood"
    adata.obs["scgen_split"] = pd.Categorical(split, categories=["train", "ood"])


def decode_latent(model, latent: np.ndarray) -> np.ndarray:
    import torch

    with torch.no_grad():
        decoded = model.module.generative(torch.as_tensor(latent, dtype=torch.float32))["px"]
    return decoded.cpu().numpy()


def latent_delta_for_condition(
    adata: ad.AnnData,
    latent_all: np.ndarray,
    condition_id: str,
    control_indices: np.ndarray,
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> np.ndarray:
    target_indices = np.where(adata.obs[args.condition_col].astype(str).to_numpy() == condition_id)[0]
    ctrl_indices = matched_control_indices(adata.obs, target_indices, control_indices, args.batch_col, args.cell_type_col, rng)
    return latent_all[target_indices].mean(axis=0) - latent_all[ctrl_indices].mean(axis=0)


def predict_condition_response(
    model,
    adata: ad.AnnData,
    latent_all: np.ndarray,
    condition_id: str,
    delta: np.ndarray,
    control_indices: np.ndarray,
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> np.ndarray:
    target_indices = np.where(adata.obs[args.condition_col].astype(str).to_numpy() == condition_id)[0]
    ctrl_indices = matched_control_indices(adata.obs, target_indices, control_indices, args.batch_col, args.cell_type_col, rng)
    control = dense(adata.X[ctrl_indices]).astype(np.float32)
    predicted = decode_latent(model, latent_all[ctrl_indices] + delta[None, :])
    return predicted.mean(axis=0) - control.mean(axis=0)


def run_scgen_benchmark(args: argparse.Namespace) -> None:
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    import scgen
    import scvi
    import torch

    rng = np.random.default_rng(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    scvi.settings.seed = args.seed

    adata = ad.read_h5ad(args.input)
    adata.obs_names_make_unique()
    if args.cells_per_condition > 0:
        keep = choose_condition_cells(adata.obs, args.condition_col, args.cells_per_condition, args.seed)
        adata = adata[keep].copy()

    for col in [
        args.condition_col,
        args.batch_col,
        args.cell_type_col,
        args.panel_role_col,
        args.drug_a_col,
        args.drug_b_col,
        args.category_a_col,
        args.category_b_col,
    ]:
        if col not in adata.obs:
            raise ValueError(f"Missing required obs column {col!r}")
        adata.obs[col] = adata.obs[col].astype(str)

    adata.obs["scgen_condition"] = adata.obs.apply(lambda row: perturbation_label(row, args), axis=1)
    pair_meta = (
        adata.obs.loc[
            adata.obs[args.panel_role_col] == "pair",
            [args.condition_col, args.drug_a_col, args.drug_b_col, args.category_a_col, args.category_b_col],
        ]
        .drop_duplicates(args.condition_col)
        .sort_values(args.condition_col)
    )
    if args.max_pairs > 0:
        pair_meta = pair_meta.head(args.max_pairs)
        keep_conditions = set(pair_meta[args.condition_col]) | set(
            adata.obs.loc[adata.obs[args.panel_role_col] != "pair", args.condition_col]
        )
        adata = adata[adata.obs[args.condition_col].isin(keep_conditions)].copy()

    heldout_pairs = set(pair_meta[args.condition_col].astype(str))
    assign_splits(adata, args, heldout_pairs)
    response_scale = np.ones(adata.n_vars, dtype=np.float32)
    if args.standardize_features:
        response_scale = standardize_train_features(adata, out, "scgen_split")

    train_adata = adata[adata.obs["scgen_split"].astype(str) == "train"].copy()
    scgen.SCGEN.setup_anndata(
        train_adata,
        batch_key="scgen_condition",
        labels_key=args.cell_type_col,
    )
    model = scgen.SCGEN(
        train_adata,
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

    history = getattr(model, "history", None)
    if history is not None:
        try:
            pd.DataFrame(history).to_csv(out / "training_history.csv")
        except Exception:
            pass

    control_indices = np.where(adata.obs[args.panel_role_col].astype(str).to_numpy() == "control")[0]
    latent_all = np.full((adata.n_obs, args.n_latent), np.nan, dtype=np.float32)
    latent_source_indices = np.where(adata.obs[args.panel_role_col].astype(str).to_numpy() != "pair")[0]
    latent_source = adata[latent_source_indices].copy()
    latent_source.obs_names_make_unique()
    latent_all[latent_source_indices] = model.get_latent_representation(latent_source)
    singles = (
        adata.obs.loc[
            adata.obs[args.panel_role_col] == "single",
            [args.condition_col, args.drug_a_col, args.category_a_col],
        ]
        .drop_duplicates(args.condition_col)
        .copy()
    )
    single_rows = []
    delta_rows = []
    for condition_id in singles[args.condition_col].astype(str):
        response, _, _ = cell_matched_response(adata, condition_id, control_indices, args.condition_col, args.batch_col, args.cell_type_col, rng)
        response = response * response_scale
        delta = latent_delta_for_condition(adata, latent_all, condition_id, control_indices, args, rng)
        drug = str(singles.loc[singles[args.condition_col].astype(str) == condition_id, args.drug_a_col].iloc[0])
        category = str(singles.loc[singles[args.condition_col].astype(str) == condition_id, args.category_a_col].iloc[0])
        single_rows.append(
            {"condition_id": condition_id, "drug": drug, "category": category, "response": response, "delta": delta}
        )
    single_df = pd.DataFrame(single_rows)
    single_mean = {}
    latent_delta_mean = {}
    single_meta_rows = []
    for drug, group in single_df.groupby("drug", observed=False):
        response_mat = np.vstack(group["response"].to_numpy())
        delta_mat = np.vstack(group["delta"].to_numpy())
        single_mean[str(drug)] = response_mat.mean(axis=0)
        latent_delta_mean[str(drug)] = delta_mat.mean(axis=0)
        single_meta_rows.append(
            {
                "drug": str(drug),
                "category": str(group["category"].iloc[0]),
                "n_single_samples": int(len(group)),
                "sample_ids": ";".join(group["condition_id"].astype(str)),
            }
        )
        delta_rows.append(pd.Series(latent_delta_mean[str(drug)], name=str(drug)))

    pd.DataFrame(single_meta_rows).to_csv(out / "single_drug_metadata.csv", index=False)
    pd.DataFrame(single_mean).T.to_csv(out / "single_drug_observed_response.csv")
    pd.DataFrame(delta_rows).to_csv(out / "single_drug_latent_deltas.csv")

    condition_ids: list[str] = []
    observed_rows: list[np.ndarray] = []
    scgen_pred_rows: list[np.ndarray] = []
    additive_rows: list[np.ndarray] = []
    metadata_rows = []
    for _, row in pair_meta.iterrows():
        condition_id = str(row[args.condition_col])
        drug_a = str(row[args.drug_a_col])
        drug_b = str(row[args.drug_b_col])
        if drug_a not in single_mean or drug_b not in single_mean:
            continue
        observed, _, _ = cell_matched_response(adata, condition_id, control_indices, args.condition_col, args.batch_col, args.cell_type_col, rng)
        observed = observed * response_scale
        pair_delta = latent_delta_mean[drug_a] + latent_delta_mean[drug_b]
        scgen_pred = predict_condition_response(model, adata, latent_all, condition_id, pair_delta, control_indices, args, rng)
        scgen_pred = scgen_pred * response_scale
        additive = single_mean[drug_a] + single_mean[drug_b]

        condition_ids.append(condition_id)
        observed_rows.append(observed)
        scgen_pred_rows.append(scgen_pred)
        additive_rows.append(additive)
        metadata_rows.append(
            {
                "condition_id": condition_id,
                "drug_a": drug_a,
                "drug_b": drug_b,
                "category_a": str(row[args.category_a_col]),
                "category_b": str(row[args.category_b_col]),
                "category_pair": "|".join(sorted([str(row[args.category_a_col]), str(row[args.category_b_col])])),
                "combo_key": "|".join(sorted([drug_a, drug_b])),
            }
        )

    if not condition_ids:
        raise ValueError("No held-out pair conditions could be scored")

    program_names = list(map(str, adata.var_names))
    metadata = pd.DataFrame(metadata_rows)
    observed = np.vstack(observed_rows)
    scgen_pred = np.vstack(scgen_pred_rows)
    additive = np.vstack(additive_rows)

    pd.DataFrame(observed, index=condition_ids, columns=program_names).to_csv(out / "observed_response.csv")
    pd.DataFrame(scgen_pred, index=condition_ids, columns=program_names).to_csv(out / "predicted_response.csv")
    pd.DataFrame(observed - scgen_pred, index=condition_ids, columns=program_names).to_csv(
        out / "prediction_residual_response.csv"
    )
    pd.DataFrame(additive, index=condition_ids, columns=program_names).to_csv(out / "additive_predicted_response.csv")
    metadata.to_csv(out / "prediction_conditions.csv", index=False)

    scgen_metrics = metrics_frame(condition_ids, observed, scgen_pred, metadata)
    additive_metrics = metrics_frame(condition_ids, observed, additive, metadata)
    scgen_metrics.to_csv(out / "prediction_metrics_by_condition.csv", index=False)
    additive_metrics.to_csv(out / "additive_metrics_by_condition.csv", index=False)
    top_residual_programs(condition_ids, program_names, observed, scgen_pred, args.top_n).to_csv(
        out / "top_prediction_residual_programs.csv", index=False
    )

    summary_rows = [
        {"model": "scgen_latent_additive_all_pairs_heldout", **summarize_metrics(scgen_metrics, observed, scgen_pred)},
        {"model": "observed_single_drug_additive_baseline", **summarize_metrics(additive_metrics, observed, additive)},
    ]
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "prediction_metrics_summary.csv", index=False)

    run_summary = {
        "input": args.input,
        "output_dir": str(out),
        "n_cells": int(adata.n_obs),
        "n_programs": int(adata.n_vars),
        "n_train_cells": int((adata.obs["scgen_split"] == "train").sum()),
        "n_ood_cells": int((adata.obs["scgen_split"] == "ood").sum()),
        "n_heldout_pairs_scored": int(len(condition_ids)),
        "max_epochs": int(args.max_epochs),
        "batch_size": int(args.batch_size),
        "n_latent": int(args.n_latent),
        "standardize_features": bool(args.standardize_features),
        "elapsed_seconds": round(time.time() - started, 1),
        "summary": summary_rows,
    }
    (out / "summary.json").write_text(json.dumps(clean_json(run_summary), indent=2) + "\n")
    print(json.dumps(clean_json(run_summary), indent=2))
