#!/usr/bin/env python3
"""Shared PerturbNet double-aware leave-one-combination-out (LOCO) benchmark
implementation (see
benchmarks/helpers/drug_pair_perturbnet.py's module docstring for the
VAE-backend-fallback rationale, which applies identically here).

Each fold trains on controls, single-drug cells, and all pair cells except
one unordered drug combination; the held-out combination is predicted from
matched control cells.

"Unscoreable" folds are skipped before training (a combo where drug_a or
drug_b never has its own single-drug profile, so the fold could score
nothing). On the PBMC panel every drug has a single-drug profile, so every
fold is scoreable.

``TorchVAE``/``make_vae``/``covariate_matrix``/``fingerprint_conditions``/
``make_flow_loader``/``train_flow``/``predict_pair_response`` are imported
from ``drug_pair_perturbnet.py`` rather than redefined here.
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
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from drug_pair_perturbnet import (
    covariate_matrix,
    fingerprint_conditions,
    make_flow_loader,
    make_vae,
    predict_pair_response,
    train_flow,
)
from pbmc_utils import choose_condition_cells, dense, standardize_train_features
from ping.metrics import clean_json
from ping.predict import cell_matched_response, metrics_frame, summarize_metric_table as summarize_metrics, top_residual_programs


def combo_key(drug_a: str, drug_b: str) -> str:
    return "|".join(sorted([str(drug_a), str(drug_b)]))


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


def assign_fold_splits(
    adata: ad.AnnData,
    args: argparse.Namespace,
    heldout_conditions: set[str],
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    condition = adata.obs[args.condition_col].astype(str)
    heldout_mask = condition.isin(heldout_conditions).to_numpy()
    split = np.full(adata.n_obs, "train", dtype=object)
    split[heldout_mask] = "ood"
    trainable = np.where(~heldout_mask)[0]
    n_valid = int(round(args.validation_fraction * len(trainable)))
    if n_valid > 0:
        valid_idx = rng.choice(trainable, size=n_valid, replace=False)
        split[valid_idx] = "valid"
    adata.obs["perturbnet_split"] = pd.Categorical(split, categories=["train", "valid", "ood"])


def single_drug_responses(
    adata: ad.AnnData,
    args: argparse.Namespace,
    control_indices: np.ndarray,
    response_scale: np.ndarray,
    rng: np.random.Generator,
) -> tuple[dict[str, np.ndarray], list[dict[str, str | int]]]:
    singles = (
        adata.obs.loc[
            adata.obs[args.panel_role_col] == "single",
            [args.condition_col, args.drug_a_col, args.category_a_col],
        ]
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


def train_perturbnet_fold(
    adata: ad.AnnData,
    args: argparse.Namespace,
    drugs: list[str],
    drug_to_idx: dict[str, int],
    fingerprints: np.ndarray,
    cov_maps: dict[str, dict[str, int]],
    fold_seed: int,
    device: torch.device,
):
    from drug_pair_chemcpa import drug_matrix
    from perturbnet.net2net.modules.flow.flatflow import ConditionalFlatCouplingFlow

    torch.manual_seed(fold_seed)
    np.random.seed(fold_seed)

    drug_all = drug_matrix(adata.obs, args, drug_to_idx)
    fp_all = fingerprint_conditions(drug_all, fingerprints)
    cov_all = covariate_matrix(adata.obs, args, cov_maps)
    condition_all = np.concatenate([fp_all, cov_all], axis=1).astype(np.float32)

    split = adata.obs["perturbnet_split"].astype(str).to_numpy()
    train_idx = np.where(split == "train")[0]
    valid_idx = np.where(split == "valid")[0]
    train_x = dense(adata.X[train_idx]).astype(np.float32)
    valid_x = dense(adata.X[valid_idx]).astype(np.float32)

    vae, vae_backend = make_vae(args, train_x, valid_x, device)
    vae.train_np(
        train_data=train_x,
        use_validation=len(valid_idx) > 0,
        valid_data=valid_x if len(valid_idx) > 0 else None,
        n_epochs=args.vae_epochs,
        batch_size=args.batch_size,
        early_stop_limit=args.patience,
        threshold=1e-4,
        verbose=False,
    )

    latent_all = vae.encode_mean(dense(adata.X).astype(np.float32)).astype(np.float32)
    flow = ConditionalFlatCouplingFlow(
        conditioning_dim=condition_all.shape[1],
        embedding_dim=args.n_latent,
        conditioning_depth=args.flow_conditioning_depth,
        conditioning_hidden_dim=args.flow_conditioning_width,
        n_flows=args.flow_blocks,
        in_channels=args.n_latent,
        hidden_dim=args.flow_hidden_width,
        hidden_depth=args.flow_hidden_depth,
        activation="none",
        conditioner_use_bn=True,
    ).to(device)
    train_loader = make_flow_loader(latent_all, condition_all, train_idx, args.batch_size, shuffle=True)
    valid_loader = make_flow_loader(latent_all, condition_all, valid_idx, args.batch_size, shuffle=False)
    flow_history, best_state, best_valid = train_flow(flow, train_loader, valid_loader, args, device)
    if best_state is not None:
        flow.load_state_dict(best_state)

    vae_history = pd.DataFrame(
        {
            "epoch": np.arange(1, len(vae.train_loss) + 1),
            "train_loss": vae.train_loss,
            "valid_loss": vae.valid_loss,
        }
    )
    flow_history_df = pd.DataFrame(flow_history)
    return vae, vae_backend, flow, cov_all, len(train_idx), len(valid_idx), vae_history, flow_history_df, best_valid


def run_perturbnet_loco_benchmark(args: argparse.Namespace, smiles_by_drug: dict[str, str]) -> None:
    from drug_pair_chemcpa import morgan_fingerprints

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(Path("external/PerturbNet-main").resolve()))
    rng = np.random.default_rng(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    base = ad.read_h5ad(args.input)
    base.obs_names_make_unique()
    if args.cells_per_condition > 0:
        keep = choose_condition_cells(base.obs, args.condition_col, args.cells_per_condition, args.seed)
        base = base[keep].copy()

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
        if col not in base.obs:
            raise ValueError(f"Missing required obs column {col!r}")
        base.obs[col] = base.obs[col].astype(str)

    pair_meta = build_pair_metadata(base, args)

    singles_obs = base.obs.loc[base.obs[args.panel_role_col] == "single"].copy()
    drugs = sorted(set(singles_obs[args.drug_a_col].astype(str)))
    for drug in drugs:
        if drug not in smiles_by_drug:
            raise ValueError(f"Missing SMILES for drug {drug!r}")

    # A LOCO fold can only ever score a condition if its held-out combo's two
    # drugs both have a real single-drug profile (the loop below skips any
    # condition where drug_a/drug_b isn't in single_mean) -- see module
    # docstring for why this filter is applied unconditionally.
    drug_set = set(drugs)
    fold_keys = pair_meta["combo_key"].drop_duplicates().astype(str).tolist()
    scoreable_by_combo = {
        row["combo_key"]: (row[args.drug_a_col] in drug_set and row[args.drug_b_col] in drug_set)
        for _, row in pair_meta.drop_duplicates("combo_key").iterrows()
    }
    n_before_filter = len(fold_keys)
    fold_keys = [k for k in fold_keys if scoreable_by_combo.get(k, False)]
    print(f"Filtered {n_before_filter} possible combos down to {len(fold_keys)} scoreable folds (both drugs have a single-drug profile).", flush=True)
    if args.max_folds > 0:
        fold_keys = fold_keys[: args.max_folds]
    if not fold_keys:
        raise ValueError("No pair combinations found")
    drug_to_idx = {drug: i for i, drug in enumerate(drugs)}
    pd.DataFrame({"drug": drugs, "smiles": [smiles_by_drug[d] for d in drugs]}).to_csv(out / "drug_smiles.csv", index=False)
    fingerprints = morgan_fingerprints(drugs, smiles_by_drug, args.fingerprint_bits)
    pd.DataFrame(fingerprints, index=drugs).to_csv(out / "drug_morgan_fingerprints.csv")

    cov_maps = {
        args.cell_type_col: {x: i for i, x in enumerate(sorted(base.obs[args.cell_type_col].astype(str).unique()))},
        args.batch_col: {x: i for i, x in enumerate(sorted(base.obs[args.batch_col].astype(str).unique()))},
    }
    (out / "covariate_maps.json").write_text(json.dumps(cov_maps, indent=2) + "\n")

    condition_ids: list[str] = []
    observed_rows: list[np.ndarray] = []
    predicted_rows: list[np.ndarray] = []
    additive_rows: list[np.ndarray] = []
    metadata_rows = []
    single_meta_by_drug: dict[str, dict[str, str | int]] = {}
    fold_rows = []
    scale_rows = []
    vae_history_rows = []
    flow_history_rows = []

    start = time.time()
    for fold_idx, fold_key in enumerate(fold_keys, start=1):
        heldout_conditions = set(pair_meta.loc[pair_meta["combo_key"] == fold_key, args.condition_col].astype(str))
        adata = base.copy()
        fold_seed = args.seed + fold_idx - 1
        assign_fold_splits(adata, args, heldout_conditions, fold_seed)
        response_scale = standardize_train_features(adata, out, "perturbnet_split")
        for program, scale in zip(map(str, adata.var_names), response_scale):
            scale_rows.append({"fold": fold_key, "program": program, "train_sd": float(scale)})

        fold_start = time.time()
        vae, vae_backend, flow, cov_all, n_train_cells, n_valid_cells, vae_history, flow_history, best_valid = train_perturbnet_fold(
            adata,
            args,
            drugs,
            drug_to_idx,
            fingerprints,
            cov_maps,
            fold_seed,
            device,
        )
        vae_history["fold"] = fold_key
        vae_history_rows.append(vae_history)
        flow_history["fold"] = fold_key
        flow_history_rows.append(flow_history)

        control_indices = np.where(adata.obs[args.panel_role_col].astype(str).to_numpy() == "control")[0]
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
            observed, _, _ = cell_matched_response(adata, condition_id, control_indices, args.condition_col, args.batch_col, args.cell_type_col, fold_rng)
            observed = observed * response_scale
            pair_drugs = np.zeros(len(drugs), dtype=np.float32)
            pair_drugs[drug_to_idx[drug_a]] = 1.0
            pair_drugs[drug_to_idx[drug_b]] = 1.0
            pair_fingerprint = pair_drugs @ fingerprints
            predicted = predict_pair_response(
                flow, vae, adata, condition_id, pair_fingerprint, control_indices, cov_all, args, fold_rng, device
            )
            predicted = predicted * response_scale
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
                    "n_validation_cells": int(n_valid_cells),
                    "vae_backend": vae_backend,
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
                "n_validation_cells": int(n_valid_cells),
                "vae_backend": vae_backend,
                "vae_epochs_run": int(len(vae_history)),
                "flow_epochs_run": int(len(flow_history)),
                "best_flow_validation_nll": float(best_valid),
                "elapsed_seconds": float(elapsed),
            }
        )
        print(
            (
                f"fold {fold_idx}/{len(fold_keys)} {fold_key}: scored {fold_condition_count} condition(s), "
                f"vae_epochs={len(vae_history)}, flow_epochs={len(flow_history)}, elapsed={elapsed:.1f}s"
            ),
            flush=True,
        )

    if not condition_ids:
        raise ValueError("No held-out pair conditions could be scored")

    program_names = list(map(str, base.var_names))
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
    pd.DataFrame(single_meta_by_drug.values()).sort_values("drug").to_csv(out / "single_drug_metadata.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(out / "fold_summary.csv", index=False)
    pd.DataFrame(scale_rows).to_csv(out / "feature_standardization_by_fold.csv", index=False)
    if vae_history_rows:
        pd.concat(vae_history_rows, ignore_index=True).to_csv(out / "vae_training_history.csv", index=False)
    if flow_history_rows:
        pd.concat(flow_history_rows, ignore_index=True).to_csv(out / "flow_training_history.csv", index=False)

    perturbnet_metrics = metrics_frame(condition_ids, observed, predicted, metadata)
    additive_metrics = metrics_frame(condition_ids, observed, additive, metadata)
    perturbnet_metrics.to_csv(out / "prediction_metrics_by_condition.csv", index=False)
    additive_metrics.to_csv(out / "additive_metrics_by_condition.csv", index=False)
    top_residual_programs(condition_ids, program_names, observed, predicted, args.top_n).to_csv(
        out / "top_prediction_residual_programs.csv", index=False
    )

    summary_rows = [
        {"model": "perturbnet_rdkit_cinn_leave_one_combination_out", **summarize_metrics(perturbnet_metrics, observed, predicted)},
        {"model": "observed_single_drug_additive_baseline", **summarize_metrics(additive_metrics, observed, additive)},
    ]
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "prediction_metrics_summary.csv", index=False)

    run_summary = {
        "input": args.input,
        "output_dir": str(out),
        "benchmark_category": "double_aware_leave_one_combination_out",
        "condition_representation": "summed_rdkit_morgan_fingerprint_plus_covariates",
        "vae_backend": args.vae_backend,
        "n_cells": int(base.n_obs),
        "n_programs": int(base.n_vars),
        "n_folds": int(len(fold_keys)),
        "n_heldout_conditions_scored": int(len(condition_ids)),
        "vae_epochs": int(args.vae_epochs),
        "flow_epochs": int(args.flow_epochs),
        "batch_size": int(args.batch_size),
        "n_latent": int(args.n_latent),
        "fingerprint_bits": int(args.fingerprint_bits),
        "elapsed_seconds": float(time.time() - start),
        "summary": summary_rows,
    }
    (out / "summary.json").write_text(json.dumps(clean_json(run_summary), indent=2) + "\n")
    print(json.dumps(clean_json(run_summary), indent=2))
