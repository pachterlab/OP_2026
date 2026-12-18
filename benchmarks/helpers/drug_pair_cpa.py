#!/usr/bin/env python3
"""Shared CPA drug-pair prediction benchmark implementation.

Called by ``benchmarks/pbmc/run_cpa_pbmc_drug_panel.py``.

Intentionally response-space apples-to-apples with PING: uses the saved
cell-by-program AnnData as CPA's input, holds out drug-pair cells from CPA
training, predicts held-out pair program scores from matched control
cells, and scores condition-level response vectors in the same
program-space basis.

Dataset-independent choices:
  - `categorical_covariate_keys` is only passed when the cell-type column
    actually varies -- a single-category covariate makes CPA's
    adversarial classifier a degenerate one-class problem and training
    unstable. PBMC always has >1 cell type.
  - `--use-gpu` passes `use_gpu=True` to `model.train()` (default `False`).
  - `elapsed_seconds` timing is always written to `summary.json`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pbmc"))
from pbmc_utils import choose_condition_cells, dense, standardize_train_features
from ping.predict import (
    cell_matched_response,
    matched_control_indices,
    metrics_frame,
    summarize_metric_table as summarize_metrics,
    top_residual_programs,
)

CONTROL_PERTURBATION = "ctrl"


def sanitize_drug(value: str) -> str:
    value = str(value).strip()
    if value == "" or value.lower() == "nan":
        return ""
    value = re.sub(r"\s+", " ", value)
    return value.replace("+", " plus ")


def perturbation_and_dose(row: pd.Series, args: argparse.Namespace) -> tuple[str, str]:
    role = str(row[args.panel_role_col])
    if role == "control":
        return CONTROL_PERTURBATION, "1.0"
    if role == "single":
        return sanitize_drug(row[args.drug_a_col]), "1.0"
    if role == "pair":
        drug_a = sanitize_drug(row[args.drug_a_col])
        drug_b = sanitize_drug(row[args.drug_b_col])
        return f"{drug_a}+{drug_b}", "1.0+1.0"
    raise ValueError(f"Unexpected panel role: {role!r}")


def assign_splits(adata: ad.AnnData, args: argparse.Namespace, heldout_pairs: set[str]) -> None:
    rng = np.random.default_rng(args.seed)
    obs = adata.obs
    split = np.full(adata.n_obs, "train", dtype=object)

    pair_mask = obs[args.condition_col].astype(str).isin(heldout_pairs).to_numpy()
    split[pair_mask] = "ood"

    trainable = np.where(~pair_mask)[0]
    n_valid = int(round(args.validation_fraction * len(trainable)))
    if n_valid > 0:
        valid_idx = rng.choice(trainable, size=n_valid, replace=False)
        split[valid_idx] = "test"

    adata.obs["cpa_split"] = pd.Categorical(split, categories=["train", "test", "ood"])


def predict_condition_response(
    model,
    adata: ad.AnnData,
    condition_id: str,
    control_indices: np.ndarray,
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    target_indices = np.where(adata.obs[args.condition_col].astype(str).to_numpy() == condition_id)[0]
    ctrl_indices = matched_control_indices(adata.obs, target_indices, control_indices, args.batch_col, args.cell_type_col, rng)
    feed = adata[target_indices].copy()
    control = dense(adata.X[ctrl_indices]).astype(np.float32)
    feed.X = control.copy()
    model.predict(feed, batch_size=args.batch_size, n_samples=1, return_mean=True)
    predicted = np.asarray(feed.obsm["CPA_pred"], dtype=np.float32)
    return predicted.mean(axis=0) - control.mean(axis=0), ctrl_indices


def run_cpa_benchmark(args: argparse.Namespace) -> None:
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    import cpa

    rng = np.random.default_rng(args.seed)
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

    pert_dose = adata.obs.apply(lambda row: perturbation_and_dose(row, args), axis=1)
    adata.obs["cpa_perturbation"] = [x[0] for x in pert_dose]
    adata.obs["cpa_dose"] = [x[1] for x in pert_dose]

    pair_meta = (
        adata.obs.loc[adata.obs[args.panel_role_col] == "pair",
                      [args.condition_col, args.drug_a_col, args.drug_b_col, args.category_a_col, args.category_b_col]]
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
        response_scale = standardize_train_features(adata, out, "cpa_split")

    # Only pass a categorical covariate that actually varies -- a
    # single-category covariate makes CPA's adversarial covariate
    # classifier a degenerate one-class problem, which makes training
    # unstable. PBMC always has >1 cell type.
    categorical_covariate_keys = (
        [args.cell_type_col] if adata.obs[args.cell_type_col].nunique() > 1 else []
    )
    cpa.CPA.pert_encoder = None
    cpa.CPA.covars_encoder = None
    cpa.CPA.pert_smiles_map = None
    cpa.CPA.setup_anndata(
        adata,
        perturbation_key="cpa_perturbation",
        dosage_key="cpa_dose",
        control_group=CONTROL_PERTURBATION,
        batch_key=args.batch_col,
        categorical_covariate_keys=categorical_covariate_keys,
        layer=None,
        is_count_data=False,
        max_comb_len=2,
    )

    model = cpa.CPA(
        adata=adata,
        split_key="cpa_split",
        train_split="train",
        valid_split="test",
        test_split="ood",
        n_latent=args.n_latent,
        recon_loss="gauss",
        doser_type="logsigm",
        n_hidden_encoder=args.hidden_width,
        n_layers_encoder=args.hidden_layers,
        n_hidden_decoder=args.hidden_width,
        n_layers_decoder=args.hidden_layers,
        n_hidden_doser=args.doser_hidden_width,
        n_layers_doser=1,
        dropout_rate_encoder=0.05,
        dropout_rate_decoder=0.05,
        variational=False,
        seed=args.seed,
    )
    model.train(
        max_epochs=args.max_epochs,
        use_gpu=args.use_gpu,
        batch_size=args.batch_size,
        plan_kwargs={
            "adv_steps": 1,
            "n_epochs_mixup_warmup": 0,
            "mixup_alpha": 0.0,
            "n_epochs_verbose": 5,
        },
        save_path=str(out / "model") if args.save_model else False,
        check_val_every_n_epoch=max(1, min(5, args.max_epochs)),
        early_stopping_patience=max(2, min(8, args.max_epochs)),
        enable_progress_bar=True,
    )

    if model.epoch_history is not None:
        model.epoch_history.to_csv(out / "training_history.csv", index=False)

    control_indices = np.where(adata.obs[args.panel_role_col].astype(str).to_numpy() == "control")[0]
    singles = (
        adata.obs.loc[adata.obs[args.panel_role_col] == "single", [args.condition_col, args.drug_a_col, args.category_a_col]]
        .drop_duplicates(args.condition_col)
        .copy()
    )
    single_rows = []
    for condition_id in singles[args.condition_col].astype(str):
        response, _, _ = cell_matched_response(adata, condition_id, control_indices, args.condition_col, args.batch_col, args.cell_type_col, rng)
        response = response * response_scale
        drug = str(singles.loc[singles[args.condition_col].astype(str) == condition_id, args.drug_a_col].iloc[0])
        category = str(singles.loc[singles[args.condition_col].astype(str) == condition_id, args.category_a_col].iloc[0])
        single_rows.append({"condition_id": condition_id, "drug": drug, "category": category, "response": response})
    single_df = pd.DataFrame(single_rows)
    single_mean = {}
    single_meta_rows = []
    for drug, group in single_df.groupby("drug", observed=False):
        mat = np.vstack(group["response"].to_numpy())
        single_mean[str(drug)] = mat.mean(axis=0)
        single_meta_rows.append(
            {
                "drug": str(drug),
                "category": str(group["category"].iloc[0]),
                "n_single_samples": int(len(group)),
                "sample_ids": ";".join(group["condition_id"].astype(str)),
            }
        )
    pd.DataFrame(single_meta_rows).to_csv(out / "single_drug_metadata.csv", index=False)
    pd.DataFrame(single_mean).T.to_csv(out / "single_drug_observed_response.csv")

    condition_ids: list[str] = []
    observed_rows: list[np.ndarray] = []
    cpa_pred_rows: list[np.ndarray] = []
    additive_rows: list[np.ndarray] = []
    metadata_rows = []
    for _, row in pair_meta.iterrows():
        condition_id = str(row[args.condition_col])
        drug_a = str(row[args.drug_a_col])
        drug_b = str(row[args.drug_b_col])
        if drug_a not in single_mean or drug_b not in single_mean:
            continue
        observed, _, _ = cell_matched_response(adata, condition_id, control_indices, args.condition_col, args.batch_col, args.cell_type_col, rng)
        cpa_pred, _ = predict_condition_response(model, adata, condition_id, control_indices, args, rng)
        observed = observed * response_scale
        cpa_pred = cpa_pred * response_scale
        additive = single_mean[drug_a] + single_mean[drug_b]

        condition_ids.append(condition_id)
        observed_rows.append(observed)
        cpa_pred_rows.append(cpa_pred)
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
    cpa_pred = np.vstack(cpa_pred_rows)
    additive = np.vstack(additive_rows)

    pd.DataFrame(observed, index=condition_ids, columns=program_names).to_csv(out / "observed_response.csv")
    pd.DataFrame(cpa_pred, index=condition_ids, columns=program_names).to_csv(out / "predicted_response.csv")
    pd.DataFrame(observed - cpa_pred, index=condition_ids, columns=program_names).to_csv(
        out / "prediction_residual_response.csv"
    )
    pd.DataFrame(additive, index=condition_ids, columns=program_names).to_csv(out / "additive_predicted_response.csv")
    metadata.to_csv(out / "prediction_conditions.csv", index=False)

    cpa_metrics = metrics_frame(condition_ids, observed, cpa_pred, metadata)
    additive_metrics = metrics_frame(condition_ids, observed, additive, metadata)
    cpa_metrics.to_csv(out / "prediction_metrics_by_condition.csv", index=False)
    additive_metrics.to_csv(out / "additive_metrics_by_condition.csv", index=False)
    top_residual_programs(condition_ids, program_names, observed, cpa_pred, args.top_n).to_csv(
        out / "top_prediction_residual_programs.csv", index=False
    )

    summary_rows = [
        {"model": "cpa_program_space_all_pairs_heldout", **summarize_metrics(cpa_metrics, observed, cpa_pred)},
        {"model": "observed_single_drug_additive_baseline", **summarize_metrics(additive_metrics, observed, additive)},
    ]
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "prediction_metrics_summary.csv", index=False)

    run_summary = {
        "input": args.input,
        "output_dir": str(out),
        "n_cells": int(adata.n_obs),
        "n_programs": int(adata.n_vars),
        "n_train_cells": int((adata.obs["cpa_split"] == "train").sum()),
        "n_validation_cells": int((adata.obs["cpa_split"] == "test").sum()),
        "n_ood_cells": int((adata.obs["cpa_split"] == "ood").sum()),
        "n_heldout_pairs_scored": int(len(condition_ids)),
        "max_epochs": int(args.max_epochs),
        "batch_size": int(args.batch_size),
        "n_latent": int(args.n_latent),
        "standardize_features": bool(args.standardize_features),
        "elapsed_seconds": round(time.time() - started, 1),
        "summary": summary_rows,
    }
    (out / "summary.json").write_text(json.dumps(run_summary, indent=2) + "\n")
    print(json.dumps(run_summary, indent=2))
