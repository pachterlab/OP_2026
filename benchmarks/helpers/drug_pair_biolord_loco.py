#!/usr/bin/env python3
"""Shared biolord double-aware leave-one-combination-out (LOCO) benchmark
implementation (see
benchmarks/helpers/drug_pair_biolord.py's module docstring for the
descriptor-tolerance rationale, which applies identically here).

The descriptor function is drug_pair_biolord.py's condition_drug_descriptor.

``benchmarks/helpers/biolord_compat.py``'s ``patch_biolord_gpu()`` is called from
inside each fold's training but NOT
from the all-pairs benchmark (drug_pair_biolord.py never imports it).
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pbmc"))
from biolord_compat import patch_biolord_gpu
from drug_pair_biolord import attach_drug_descriptor, condition_drug_descriptor
from pbmc_utils import choose_condition_cells, standardize_train_features
from ping.predict import metrics_frame, summarize_metric_table as summarize_metrics, top_residual_programs
from run_biolord_full_new_drug_panel import observed_and_predicted_response


def combo_key(a: str, b: str) -> str:
    return "|".join(sorted([str(a), str(b)]))


def train_biolord_fold(adata, args, fold_seed: int):
    import biolord
    patch_biolord_gpu()

    np.random.seed(fold_seed)
    biolord.Biolord.setup_anndata(
        adata,
        ordered_attributes_keys=["drug_descriptor"],
        categorical_attributes_keys=[args.cell_type_col],
        retrieval_attribute_key=None,
    )
    model = biolord.Biolord(
        adata, n_latent=args.n_latent, train_classifiers=False,
        split_key="chemcpa_split", train_split="train", valid_split="valid", test_split="ood",
    )
    model.train(
        max_epochs=args.max_epochs, accelerator=args.accelerator, batch_size=args.batch_size,
        early_stopping=True, early_stopping_patience=args.early_stopping_patience,
        enable_checkpointing=False,
        plan_kwargs={"attribute_nn_lr": 1e-4, "attribute_nn_wd": 1e-4},
    )
    return model


def run_biolord_loco_benchmark(args: argparse.Namespace, smiles_by_drug: dict[str, str], method_label: str) -> None:
    from drug_pair_chemcpa import morgan_fingerprints

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    rng = np.random.default_rng(args.seed)
    np.random.seed(args.seed)

    base = ad.read_h5ad(args.input)
    base.obs_names_make_unique()
    if args.cells_per_condition > 0:
        keep = choose_condition_cells(base.obs, args.condition_col, args.cells_per_condition, args.seed)
        base = base[keep].copy()

    for col in [
        args.condition_col, args.batch_col, args.cell_type_col, args.panel_role_col,
        args.drug_a_col, args.drug_b_col, args.category_a_col, args.category_b_col,
    ]:
        if col not in base.obs:
            raise ValueError(f"Missing required obs column {col!r}")
        base.obs[col] = base.obs[col].astype(str)

    pair_meta = (
        base.obs.loc[
            base.obs[args.panel_role_col] == "pair",
            [args.condition_col, args.drug_a_col, args.drug_b_col, args.category_a_col, args.category_b_col],
        ]
        .drop_duplicates(args.condition_col)
        .sort_values(args.condition_col)
    )
    pair_meta["combo_key"] = [
        combo_key(a, b) for a, b in zip(pair_meta[args.drug_a_col].astype(str), pair_meta[args.drug_b_col].astype(str))
    ]
    fold_keys = pair_meta["combo_key"].drop_duplicates().astype(str).tolist()
    if args.max_folds > 0:
        fold_keys = fold_keys[: args.max_folds]
    if not fold_keys:
        raise ValueError("No pair combinations found")

    drugs = sorted(set(base.obs.loc[base.obs[args.panel_role_col] == "single", args.drug_a_col].astype(str)))
    pd.DataFrame({"drug": drugs, "smiles": [smiles_by_drug[d] for d in drugs]}).to_csv(out / "drug_smiles.csv", index=False)
    fingerprints = pd.DataFrame(morgan_fingerprints(drugs, smiles_by_drug, args.fingerprint_bits), index=drugs)
    fingerprints.to_csv(out / "drug_morgan_fingerprints.csv")

    program_names = list(map(str, base.var_names))
    condition_ids: list[str] = []
    observed_rows: list[np.ndarray] = []
    predicted_rows: list[np.ndarray] = []
    additive_rows: list[np.ndarray] = []
    metadata_rows: list[dict] = []
    fold_rows: list[dict] = []

    for fold_idx, fold_key in enumerate(fold_keys, start=1):
        heldout_conditions = set(pair_meta.loc[pair_meta["combo_key"] == fold_key, args.condition_col].astype(str))
        adata = base.copy()
        cond = adata.obs[args.condition_col].astype(str).to_numpy()
        is_ood = np.isin(cond, list(heldout_conditions))
        split = np.where(is_ood, "ood", "train").astype(object)
        # carve a validation fraction out of the (non-ood) trainable rows for
        # biolord's early stopping
        trainable = np.where(~is_ood)[0]
        fold_rng = np.random.default_rng(args.seed + fold_idx)
        n_valid = int(round(args.validation_fraction * len(trainable)))
        if n_valid > 0:
            valid_idx = fold_rng.choice(trainable, size=n_valid, replace=False)
            split[valid_idx] = "valid"
        adata.obs["chemcpa_split"] = pd.Categorical(split, categories=["train", "valid", "ood"])

        response_scale = standardize_train_features(adata, out, "chemcpa_split")
        attach_drug_descriptor(adata, fingerprints, args)
        adata.obs[args.cell_type_col] = adata.obs[args.cell_type_col].astype("category")
        adata.obs["chemcpa_split"] = adata.obs["chemcpa_split"].astype(str).astype("category")

        fold_start = time.time()
        model = train_biolord_fold(adata, args, args.seed + fold_idx - 1)

        control_indices = np.where(adata.obs[args.panel_role_col].astype(str).to_numpy() == "control")[0]
        # single-drug responses (this fold's model) for the additive baseline
        single_mean: dict[str, np.ndarray] = {}
        singles = (
            adata.obs.loc[adata.obs[args.panel_role_col] == "single", [args.condition_col, args.drug_a_col]]
            .drop_duplicates(args.condition_col)
        )
        per_drug: dict[str, list[np.ndarray]] = {}
        for scond in singles[args.condition_col].astype(str):
            srow = adata.obs.loc[adata.obs[args.condition_col].astype(str) == scond].iloc[0]
            descriptor = condition_drug_descriptor(srow, args, fingerprints)
            obs_s, _ = observed_and_predicted_response(model, adata, scond, descriptor, control_indices, args, fold_rng)
            drug = str(singles.loc[singles[args.condition_col].astype(str) == scond, args.drug_a_col].iloc[0])
            per_drug.setdefault(drug, []).append(obs_s * response_scale)
        for drug, arrs in per_drug.items():
            single_mean[drug] = np.vstack(arrs).mean(axis=0)

        fold_n = 0
        for _, row in pair_meta.loc[pair_meta["combo_key"] == fold_key].iterrows():
            condition_id = str(row[args.condition_col])
            drug_a, drug_b = str(row[args.drug_a_col]), str(row[args.drug_b_col])
            if drug_a not in single_mean or drug_b not in single_mean:
                continue
            full_row = adata.obs.loc[adata.obs[args.condition_col].astype(str) == condition_id].iloc[0]
            descriptor = condition_drug_descriptor(full_row, args, fingerprints)
            observed, predicted = observed_and_predicted_response(
                model, adata, condition_id, descriptor, control_indices, args, fold_rng
            )
            observed, predicted = observed * response_scale, predicted * response_scale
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
                }
            )
            fold_n += 1
        elapsed = time.time() - fold_start
        fold_rows.append({"fold": fold_key, "fold_index": fold_idx, "n_heldout_conditions": fold_n,
                          "elapsed_seconds": round(elapsed, 1)})
        print(f"fold {fold_idx}/{len(fold_keys)} {fold_key}: scored {fold_n} condition(s) in {elapsed:.1f}s", flush=True)

    if not condition_ids:
        raise ValueError("No held-out pair conditions could be scored")

    metadata = pd.DataFrame(metadata_rows)
    observed = np.vstack(observed_rows)
    predicted = np.vstack(predicted_rows)
    additive = np.vstack(additive_rows)

    pd.DataFrame(observed, index=condition_ids, columns=program_names).to_csv(out / "observed_response.csv")
    pd.DataFrame(predicted, index=condition_ids, columns=program_names).to_csv(out / "predicted_response.csv")
    pd.DataFrame(observed - predicted, index=condition_ids, columns=program_names).to_csv(
        out / "prediction_residual_response.csv"
    )
    pd.DataFrame(additive, index=condition_ids, columns=program_names).to_csv(out / "additive_predicted_response.csv")
    metadata.to_csv(out / "prediction_conditions.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(out / "fold_summary.csv", index=False)

    biolord_metrics = metrics_frame(condition_ids, observed, predicted, metadata)
    additive_metrics = metrics_frame(condition_ids, observed, additive, metadata)
    biolord_metrics.to_csv(out / "prediction_metrics_by_condition.csv", index=False)
    additive_metrics.to_csv(out / "additive_metrics_by_condition.csv", index=False)
    top_residual_programs(condition_ids, program_names, observed, predicted, args.top_n).to_csv(
        out / "top_prediction_residual_programs.csv", index=False
    )

    summary_rows = [
        {"model": "biolord_leave_one_combination_out", **summarize_metrics(biolord_metrics, observed, predicted)},
        {"model": "observed_single_drug_additive_baseline", **summarize_metrics(additive_metrics, observed, additive)},
    ]
    pd.DataFrame(summary_rows).to_csv(out / "prediction_metrics_summary.csv", index=False)

    run_summary = {
        "method": method_label,
        "input": args.input,
        "output_dir": str(out),
        "n_folds": len(fold_keys),
        "n_heldout_pairs_scored": int(len(condition_ids)),
        "seed": int(args.seed),
        "elapsed_seconds": round(time.time() - started, 1),
        "summary": summary_rows,
    }
    (out / "summary.json").write_text(json.dumps(run_summary, default=str, indent=2) + "\n")
    print(json.dumps(run_summary, default=str, indent=2))
