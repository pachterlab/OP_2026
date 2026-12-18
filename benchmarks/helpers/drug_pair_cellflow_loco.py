#!/usr/bin/env python3
"""Shared CellFlow leave-one-combination-out benchmark implementation.

Called by ``benchmarks/pbmc/run_cellflow_loco_pbmc_drug_panel.py``.

Each fold trains on controls, single-drug cells, and all pair cells except one
unordered drug combination. The held-out combination is then predicted from
matched control cells. This is a separate benchmark category from the stricter
zero-shot all-pairs-heldout setting (``drug_pair_cellflow.py``).

`train_cellflow_fold` scans the union of drug_1 AND drug_2 for the fold's
drug vocabulary, not drug_1 alone: CellFlow needs a fingerprint for every
value it sees in either covariate column during training. On the PBMC panel
every drug also has a single-role condition, so the two sets coincide.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import optax
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pbmc"))
from pbmc_utils import clean_json
from drug_pair_cellflow import (
    NULL_DRUG,
    choose_condition_cells,
    cell_matched_response,
    dense,
    load_drug_representations,
    matched_control_indices,
    metrics_frame,
    prepare_drug_columns,
    summarize_metrics,
    top_residual_programs,
)


def combo_key(drug_a: str, drug_b: str) -> str:
    return "|".join(sorted([str(drug_a), str(drug_b)]))


def standardize_features_for_mask(x: np.ndarray, train_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    train_x = x[train_mask].astype(np.float32)
    center = train_x.mean(axis=0)
    scale = train_x.std(axis=0)
    scale[~np.isfinite(scale) | (scale <= 1e-8)] = 1.0
    return ((x.astype(np.float32) - center) / scale).astype(np.float32), scale.astype(np.float32)


def build_pair_metadata(adata: ad.AnnData, args: argparse.Namespace) -> pd.DataFrame:
    pair_meta = (
        adata.obs.loc[
            adata.obs[args.panel_role_col] == "pair",
            [args.condition_col, args.drug_a_col, args.drug_b_col, args.category_a_col, args.category_b_col],
        ]
        .drop_duplicates(args.condition_col)
        .copy()
    )
    pair_meta["combo_key"] = [
        combo_key(a, b) for a, b in zip(pair_meta[args.drug_a_col].astype(str), pair_meta[args.drug_b_col].astype(str))
    ]
    return pair_meta.sort_values(["combo_key", args.condition_col]).reset_index(drop=True)


def single_drug_responses(
    adata: ad.AnnData,
    args: argparse.Namespace,
    control_indices: np.ndarray,
    response_scale: np.ndarray,
    rng: np.random.Generator,
) -> tuple[dict[str, np.ndarray], list[dict[str, str | int]]]:
    single_obs = adata.obs.loc[adata.obs[args.panel_role_col] == "single"].copy()
    single_rows = []
    for condition_id in single_obs[args.condition_col].drop_duplicates().astype(str):
        response, _, _ = cell_matched_response(adata, condition_id, control_indices, args.condition_col, args.batch_col, args.cell_type_col, rng)
        response = response * response_scale
        row = single_obs.loc[single_obs[args.condition_col].astype(str) == condition_id].iloc[0]
        single_rows.append(
            {
                "condition_id": condition_id,
                "drug": str(row[args.drug_a_col]),
                "category": str(row[args.category_a_col]),
                "response": response,
            }
        )

    single_df = pd.DataFrame(single_rows)
    single_mean: dict[str, np.ndarray] = {}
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
    return single_mean, single_meta_rows


def train_cellflow_fold(
    adata: ad.AnnData,
    args: argparse.Namespace,
    fold_seed: int,
):
    from cellflow.model import CellFlow

    train_adata = adata[adata.obs["cellflow_split"].astype(str).to_numpy() == "train"].copy()
    train_adata.X = dense(train_adata.X).astype(np.float32)

    # Union of drug_1 AND drug_2 -- see module docstring.
    non_control = ~train_adata.obs["is_control"].astype(bool)
    drugs = sorted(
        (set(train_adata.obs.loc[non_control, "drug_1"].astype(str))
         | set(train_adata.obs.loc[non_control, "drug_2"].astype(str)))
        - {NULL_DRUG}
    )
    drug_reps = load_drug_representations(drugs, args.fingerprints_csv)
    train_adata.uns["drug_fingerprints"] = drug_reps
    adata.uns["drug_fingerprints"] = drug_reps

    cf = CellFlow(train_adata, solver="otfm")
    cf.prepare_data(
        sample_rep="X",
        control_key="is_control",
        perturbation_covariates={"drug_perturbation": ("drug_1", "drug_2")},
        perturbation_covariate_reps={"drug_perturbation": "drug_fingerprints"},
        max_combination_length=2,
        null_value=0.0,
    )
    dims = tuple([args.hidden_width] * args.n_layers)
    cf.prepare_model(
        pooling="mean",
        condition_embedding_dim=args.condition_embedding_dim,
        cond_output_dropout=0.0,
        time_freqs=args.time_freqs,
        time_encoder_dims=tuple([args.time_width] * args.n_layers),
        hidden_dims=dims,
        decoder_dims=tuple([args.decoder_width] * args.n_layers),
        hidden_dropout=0.0,
        decoder_dropout=0.0,
        optimizer=optax.adam(args.learning_rate),
        seed=fold_seed,
    )
    cf.train(num_iterations=args.num_iterations, batch_size=args.batch_size, valid_freq=args.num_iterations + 1)
    return cf, drug_reps, train_adata.n_obs, pd.DataFrame({"loss": cf.trainer.training_logs.get("loss", [])})


def predict_condition(
    cf,
    adata: ad.AnnData,
    args: argparse.Namespace,
    condition_id: str,
    drug_a: str,
    drug_b: str,
    control_indices: np.ndarray,
    response_scale: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    observed, target_indices, _ = cell_matched_response(adata, condition_id, control_indices, args.condition_col, args.batch_col, args.cell_type_col, rng)
    observed = observed * response_scale
    ctrl_indices = matched_control_indices(adata.obs, target_indices, control_indices, args.batch_col, args.cell_type_col, rng)
    pred_adata = adata[ctrl_indices].copy()
    pred_adata.X = dense(pred_adata.X).astype(np.float32)
    pred_adata.obs["is_control"] = pd.Series(True, index=pred_adata.obs.index, dtype="boolean")
    covariate_data = pd.DataFrame(
        {
            "condition_id": [condition_id],
            "drug_1": [drug_a],
            "drug_2": [drug_b],
            "is_control": [False],
        }
    )
    for col in [args.batch_col, args.cell_type_col]:
        if col in adata.obs:
            covariate_data[col] = str(adata.obs.iloc[target_indices[0]][col])
    pred = cf.predict(
        adata=pred_adata,
        sample_rep="X",
        covariate_data=covariate_data,
        condition_id_key="condition_id",
        max_steps=args.predict_max_steps,
        throw=False,
    )
    if pred is None or condition_id not in pred:
        raise ValueError(f"CellFlow did not return prediction for {condition_id!r}; keys={None if pred is None else list(pred)}")
    pred_x = np.asarray(pred[condition_id], dtype=np.float32)
    control_x = dense(pred_adata.X).astype(np.float32)
    predicted = (pred_x.mean(axis=0) - control_x.mean(axis=0)) * response_scale
    return observed, predicted


def run_cellflow_loco_benchmark(args: argparse.Namespace) -> None:
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    np.random.seed(args.seed)

    base = ad.read_h5ad(args.input)
    base.obs_names_make_unique()
    if args.cells_per_condition > 0:
        keep = choose_condition_cells(base.obs, args.condition_col, args.cells_per_condition, args.seed)
        base = base[keep].copy()

    required_cols = [
        args.condition_col,
        args.panel_role_col,
        args.drug_a_col,
        args.drug_b_col,
        args.category_a_col,
        args.category_b_col,
        args.batch_col,
        args.cell_type_col,
    ]
    for col in required_cols:
        if col not in base.obs:
            raise ValueError(f"Missing required obs column {col!r}")
        base.obs[col] = base.obs[col].astype(str)

    pair_meta = build_pair_metadata(base, args)
    fold_keys = pair_meta["combo_key"].drop_duplicates().astype(str).tolist()
    if args.max_folds > 0:
        fold_keys = fold_keys[: args.max_folds]
    if not fold_keys:
        raise ValueError("No pair combinations found")

    x_original = dense(base.X).astype(np.float32)
    program_names = list(map(str, base.var_names))
    all_drug_reps = load_drug_representations(
        sorted(set(base.obs.loc[base.obs[args.panel_role_col] != "control", args.drug_a_col].astype(str))),
        args.fingerprints_csv,
    )
    pd.DataFrame(all_drug_reps).T.to_csv(out / "drug_representations.csv")

    condition_ids: list[str] = []
    observed_rows: list[np.ndarray] = []
    predicted_rows: list[np.ndarray] = []
    additive_rows: list[np.ndarray] = []
    metadata_rows: list[dict[str, str | int | float]] = []
    single_meta_by_drug: dict[str, dict[str, str | int]] = {}
    fold_rows = []
    history_rows = []

    start = time.time()
    for fold_idx, fold_key in enumerate(fold_keys, start=1):
        heldout_conditions = set(pair_meta.loc[pair_meta["combo_key"] == fold_key, args.condition_col].astype(str))
        adata = base.copy()
        split = np.where(adata.obs[args.condition_col].astype(str).isin(heldout_conditions).to_numpy(), "ood", "train")
        adata.obs["cellflow_split"] = pd.Categorical(split, categories=["train", "ood"])
        standardized_x, response_scale = standardize_features_for_mask(x_original, split == "train")
        adata.X = standardized_x
        adata.obs = prepare_drug_columns(adata.obs, args)

        fold_seed = args.seed + fold_idx - 1
        fold_start = time.time()
        cf, _, n_train_cells, history = train_cellflow_fold(adata, args, fold_seed)
        history["fold"] = fold_key
        history["iteration"] = np.arange(1, len(history) + 1)
        history_rows.append(history)

        control_indices = np.where(adata.obs["is_control"].astype(bool).to_numpy())[0]
        fold_rng = np.random.default_rng(args.seed + 100000 + fold_idx)
        single_mean, single_meta_rows = single_drug_responses(adata, args, control_indices, response_scale, fold_rng)
        for row in single_meta_rows:
            single_meta_by_drug[str(row["drug"])] = row

        fold_condition_count = 0
        for _, row in pair_meta.loc[pair_meta["combo_key"] == fold_key].iterrows():
            condition_id = str(row[args.condition_col])
            drug_a = str(row[args.drug_a_col])
            drug_b = str(row[args.drug_b_col])
            if drug_a not in single_mean or drug_b not in single_mean:
                continue
            observed, predicted = predict_condition(
                cf,
                adata,
                args,
                condition_id,
                drug_a,
                drug_b,
                control_indices,
                response_scale,
                fold_rng,
            )
            additive = single_mean[drug_a] + single_mean[drug_b]
            condition_ids.append(condition_id)
            observed_rows.append(observed)
            predicted_rows.append(predicted)
            additive_rows.append(additive)
            metadata_rows.append(
                {
                    "condition_id": condition_id,
                    "fold": fold_key,
                    "drug_a": drug_a,
                    "drug_b": drug_b,
                    "category_a": str(row[args.category_a_col]),
                    "category_b": str(row[args.category_b_col]),
                    "category_pair": "|".join(sorted([str(row[args.category_a_col]), str(row[args.category_b_col])])),
                    "combo_key": fold_key,
                    "n_train_cells": int(n_train_cells),
                }
            )
            fold_condition_count += 1

        elapsed = time.time() - fold_start
        fold_rows.append(
            {
                "fold": fold_key,
                "fold_index": fold_idx,
                "n_heldout_conditions": int(fold_condition_count),
                "n_train_cells": int(n_train_cells),
                "elapsed_seconds": float(elapsed),
            }
        )
        print(
            f"fold {fold_idx}/{len(fold_keys)} {fold_key}: scored {fold_condition_count} condition(s) in {elapsed:.1f}s",
            flush=True,
        )

    if not condition_ids:
        raise ValueError("No held-out pair conditions could be scored")

    observed = np.vstack(observed_rows)
    predicted = np.vstack(predicted_rows)
    additive = np.vstack(additive_rows)
    metadata = pd.DataFrame(metadata_rows)

    pd.DataFrame(observed, index=condition_ids, columns=program_names).to_csv(out / "observed_response.csv")
    pd.DataFrame(predicted, index=condition_ids, columns=program_names).to_csv(out / "predicted_response.csv")
    pd.DataFrame(observed - predicted, index=condition_ids, columns=program_names).to_csv(
        out / "prediction_residual_response.csv"
    )
    pd.DataFrame(additive, index=condition_ids, columns=program_names).to_csv(out / "additive_predicted_response.csv")
    metadata.to_csv(out / "prediction_conditions.csv", index=False)
    pd.DataFrame(single_meta_by_drug.values()).sort_values("drug").to_csv(out / "single_drug_metadata.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(out / "fold_summary.csv", index=False)
    if history_rows:
        pd.concat(history_rows, ignore_index=True).to_csv(out / "training_history.csv", index=False)

    prediction_metrics = metrics_frame(condition_ids, observed, predicted, metadata)
    additive_metrics = metrics_frame(condition_ids, observed, additive, metadata)
    prediction_metrics.to_csv(out / "prediction_metrics_by_condition.csv", index=False)
    additive_metrics.to_csv(out / "additive_metrics_by_condition.csv", index=False)
    top_residual_programs(condition_ids, program_names, observed, predicted, args.top_n).to_csv(
        out / "top_prediction_residual_programs.csv", index=False
    )

    summary_rows = [
        {"model": "cellflow_otfm_rdkit_leave_one_combination_out", **summarize_metrics(prediction_metrics, observed, predicted)},
        {"model": "observed_single_drug_additive_baseline", **summarize_metrics(additive_metrics, observed, additive)},
    ]
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "prediction_metrics_summary.csv", index=False)
    run_summary = {
        "input": args.input,
        "output_dir": str(out),
        "benchmark_category": "double_aware_leave_one_combination_out",
        "n_cells": int(base.n_obs),
        "n_programs": int(base.n_vars),
        "n_folds": int(len(fold_keys)),
        "n_heldout_conditions_scored": int(len(condition_ids)),
        "num_iterations": int(args.num_iterations),
        "batch_size": int(args.batch_size),
        "drug_representation": args.fingerprints_csv if Path(args.fingerprints_csv).exists() else "one_hot",
        "elapsed_seconds": float(time.time() - start),
        "summary": summary_rows,
    }
    (out / "summary.json").write_text(json.dumps(clean_json(run_summary), indent=2) + "\n")
    print(json.dumps(clean_json(run_summary), indent=2))
