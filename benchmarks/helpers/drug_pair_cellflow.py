#!/usr/bin/env python3
"""Shared CellFlow drug-pair (all-pairs) benchmark implementation.

Called by ``benchmarks/pbmc/run_cellflow_pbmc_drug_panel.py``.

CellFlow natively accepts perturbation combinations, so the benchmark trains on
controls plus observed single-drug cells and predicts all held-out pair
conditions from matched control cells. The model sees pair identities only at
prediction time; pair cells are excluded from training.

The two wrappers differ only in CLI defaults (input path, fingerprints
source, column names).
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
from pbmc_utils import clean_json, dense, standardize_train_features
from ping.predict import (
    cell_matched_response,
    matched_control_indices,
    metrics_frame,
    summarize_metric_table as summarize_metrics,
    top_residual_programs,
)

NULL_DRUG = "__NULL__"


def choose_condition_cells(obs: pd.DataFrame, condition_col: str, cap: int, seed: int) -> np.ndarray:
    if cap <= 0:
        return np.ones(len(obs), dtype=bool)
    rng = np.random.default_rng(seed)
    keep = np.zeros(len(obs), dtype=bool)
    for _, idx in obs.groupby(condition_col, observed=False).indices.items():
        idx = np.asarray(idx)
        if len(idx) > cap:
            idx = rng.choice(idx, size=cap, replace=False)
        keep[idx] = True
    return keep


def assign_pair_holdout(adata: ad.AnnData, args: argparse.Namespace, heldout_pairs: set[str]) -> None:
    condition = adata.obs[args.condition_col].astype(str)
    split = np.where(condition.isin(heldout_pairs).to_numpy(), "ood", "train")
    adata.obs["cellflow_split"] = pd.Categorical(split, categories=["train", "ood"])


def prepare_drug_columns(obs: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    obs = obs.copy()
    role = obs[args.panel_role_col].astype(str).to_numpy()
    drug_a = obs[args.drug_a_col].astype(str).replace({"": NULL_DRUG}).to_numpy()
    drug_b = obs[args.drug_b_col].astype(str).replace({"": NULL_DRUG}).to_numpy()
    drug_1 = np.full(len(obs), NULL_DRUG, dtype=object)
    drug_2 = np.full(len(obs), NULL_DRUG, dtype=object)
    single = role == "single"
    pair = role == "pair"
    drug_1[single] = drug_a[single]
    drug_1[pair] = drug_a[pair]
    drug_2[pair] = drug_b[pair]
    obs["is_control"] = pd.Series(role == "control", index=obs.index, dtype="boolean")
    obs["drug_1"] = pd.Categorical(drug_1)
    obs["drug_2"] = pd.Categorical(drug_2)
    return obs


def load_drug_representations(drugs: list[str], fingerprints_csv: str | None) -> dict[str, np.ndarray]:
    if fingerprints_csv and Path(fingerprints_csv).exists():
        fp = pd.read_csv(fingerprints_csv, index_col=0)
        missing = sorted(set(drugs) - set(fp.index))
        if missing:
            raise ValueError(f"Missing drug fingerprints for {missing}")
        reps = {drug: fp.loc[drug].to_numpy(dtype=np.float32) for drug in drugs}
        dim = fp.shape[1]
    else:
        dim = len(drugs)
        reps = {drug: np.eye(dim, dtype=np.float32)[i] for i, drug in enumerate(drugs)}
    reps[NULL_DRUG] = np.zeros(dim, dtype=np.float32)
    return reps


def run_cellflow_benchmark(args: argparse.Namespace) -> None:
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    from cellflow.model import CellFlow

    rng = np.random.default_rng(args.seed)
    np.random.seed(args.seed)

    adata = ad.read_h5ad(args.input)
    adata.obs_names_make_unique()
    if args.cells_per_condition > 0:
        keep = choose_condition_cells(adata.obs, args.condition_col, args.cells_per_condition, args.seed)
        adata = adata[keep].copy()

    for col in [
        args.condition_col,
        args.panel_role_col,
        args.drug_a_col,
        args.drug_b_col,
        args.category_a_col,
        args.category_b_col,
        args.batch_col,
        args.cell_type_col,
    ]:
        if col in adata.obs:
            adata.obs[col] = adata.obs[col].astype(str)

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
    assign_pair_holdout(adata, args, heldout_pairs)
    response_scale = standardize_train_features(adata, out, "cellflow_split")
    adata.obs = prepare_drug_columns(adata.obs, args)

    train_mask = adata.obs["cellflow_split"].astype(str).to_numpy() == "train"
    train_adata = adata[train_mask].copy()
    train_adata.X = dense(train_adata.X).astype(np.float32)
    adata.X = dense(adata.X).astype(np.float32)

    drugs = sorted(set(train_adata.obs.loc[~train_adata.obs["is_control"].astype(bool), "drug_1"].astype(str)) - {NULL_DRUG})
    drug_reps = load_drug_representations(drugs, args.fingerprints_csv)
    train_adata.uns["drug_fingerprints"] = drug_reps
    adata.uns["drug_fingerprints"] = drug_reps
    pd.DataFrame(drug_reps).T.to_csv(out / "drug_representations.csv")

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
        seed=args.seed,
    )
    cf.train(num_iterations=args.num_iterations, batch_size=args.batch_size, valid_freq=args.num_iterations + 1)
    training_logs = pd.DataFrame({"loss": cf.trainer.training_logs.get("loss", [])})
    training_logs.to_csv(out / "training_history.csv", index=False)

    control_indices = np.where(adata.obs["is_control"].astype(bool).to_numpy())[0]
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
    cellflow_pred_rows: list[np.ndarray] = []
    additive_rows: list[np.ndarray] = []
    metadata_rows = []
    for _, row in pair_meta.iterrows():
        condition_id = str(row[args.condition_col])
        drug_a = str(row[args.drug_a_col])
        drug_b = str(row[args.drug_b_col])
        if drug_a not in single_mean or drug_b not in single_mean:
            continue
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
        cellflow_pred = (pred_x.mean(axis=0) - control_x.mean(axis=0)) * response_scale
        additive = single_mean[drug_a] + single_mean[drug_b]

        condition_ids.append(condition_id)
        observed_rows.append(observed)
        cellflow_pred_rows.append(cellflow_pred)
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
    cellflow_pred = np.vstack(cellflow_pred_rows)
    additive = np.vstack(additive_rows)

    pd.DataFrame(observed, index=condition_ids, columns=program_names).to_csv(out / "observed_response.csv")
    pd.DataFrame(cellflow_pred, index=condition_ids, columns=program_names).to_csv(out / "predicted_response.csv")
    pd.DataFrame(observed - cellflow_pred, index=condition_ids, columns=program_names).to_csv(
        out / "prediction_residual_response.csv"
    )
    pd.DataFrame(additive, index=condition_ids, columns=program_names).to_csv(out / "additive_predicted_response.csv")
    metadata.to_csv(out / "prediction_conditions.csv", index=False)

    cellflow_metrics = metrics_frame(condition_ids, observed, cellflow_pred, metadata)
    additive_metrics = metrics_frame(condition_ids, observed, additive, metadata)
    cellflow_metrics.to_csv(out / "prediction_metrics_by_condition.csv", index=False)
    additive_metrics.to_csv(out / "additive_metrics_by_condition.csv", index=False)
    top_residual_programs(condition_ids, program_names, observed, cellflow_pred, args.top_n).to_csv(
        out / "top_prediction_residual_programs.csv", index=False
    )

    summary_rows = [
        {"model": "cellflow_otfm_rdkit_all_pairs_heldout", **summarize_metrics(cellflow_metrics, observed, cellflow_pred)},
        {"model": "observed_single_drug_additive_baseline", **summarize_metrics(additive_metrics, observed, additive)},
    ]
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "prediction_metrics_summary.csv", index=False)
    run_summary = {
        "input": args.input,
        "output_dir": str(out),
        "n_cells": int(adata.n_obs),
        "n_train_cells": int(train_adata.n_obs),
        "n_programs": int(adata.n_vars),
        "n_heldout_pairs_scored": int(len(condition_ids)),
        "num_iterations": int(args.num_iterations),
        "batch_size": int(args.batch_size),
        "drug_representation": args.fingerprints_csv if Path(args.fingerprints_csv).exists() else "one_hot",
        "elapsed_seconds": round(time.time() - started, 1),
        "summary": summary_rows,
    }
    (out / "summary.json").write_text(json.dumps(clean_json(run_summary), indent=2) + "\n")
    print(json.dumps(clean_json(run_summary), indent=2))
