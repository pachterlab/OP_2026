#!/usr/bin/env python3
"""Shared biolord all-pairs benchmark implementation, called by
``benchmarks/pbmc/run_biolord_pbmc_drug_panel.py``.

The drug descriptor function here tolerates a drug absent from
``fingerprints`` (which is built from single-role drugs only), unlike
``run_biolord_full_new_drug_panel.condition_drug_descriptor`` (which
KeyErrors on a missing drug). On the PBMC pair panel every drug is also
profiled alone, so none is absent.

``smiles_by_drug`` is taken as an explicit parameter (each wrapper builds its
own dict) rather than imported from a hardcoded module-level table, matching
``drug_pair_chemcpa.py``'s ``run_chemcpa_benchmark`` convention.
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
from pbmc_utils import choose_condition_cells, standardize_train_features
from ping.predict import (
    matched_control_indices,  # re-exported for downstream LOCO scripts
    metrics_frame,
    summarize_metric_table as summarize_metrics,
    top_residual_programs,
)
from run_biolord_full_new_drug_panel import observed_and_predicted_response


def condition_drug_descriptor(row: pd.Series, args: argparse.Namespace, fingerprints: pd.DataFrame) -> np.ndarray:
    """Summed real fingerprint (not a one-hot index), tolerant of a
    single/pair role whose drug is absent from ``fingerprints`` (a drug
    never profiled alone is absent from a fingerprint table built from
    singles only -- see module docstring). Such conditions are always in the held-out "ood" split AND
    are skipped by the all-pairs scoring loop below (``if drug_a not in
    single_mean ...``), so a partial/all-zero descriptor for them is
    harmless -- it just must not KeyError while being computed, matching
    chemCPA's own ``drug_matrix()``'s ``if drug in drug_to_idx`` guard for
    the same case. A no-op for PBMC, which has no never-alone compounds."""
    dim = fingerprints.shape[1]
    out = np.zeros(dim, dtype=np.float32)
    role = str(row[args.panel_role_col])
    targets = [str(row[args.drug_a_col])] if role == "single" else (
        [str(row[args.drug_a_col]), str(row[args.drug_b_col])] if role == "pair" else []
    )
    for drug in targets:
        if drug in fingerprints.index:
            out += fingerprints.loc[drug].to_numpy(dtype=np.float32)
    return out


def attach_drug_descriptor(adata: ad.AnnData, fingerprints: pd.DataFrame, args: argparse.Namespace) -> None:
    """Reads panel_role/drug_a/drug_b straight off adata.obs (this dataset's
    own schema), unlike run_biolord_full_new_drug_panel.py's own
    attach_drug_descriptor which reads an external metadata table."""
    descriptor_dim = fingerprints.shape[1]
    descriptors = np.zeros((adata.n_obs, descriptor_dim), dtype=np.float32)
    condition = adata.obs[args.condition_col].astype(str).to_numpy()
    cache: dict[str, np.ndarray] = {}
    for cond in np.unique(condition):
        if cond not in cache:
            row = adata.obs.loc[adata.obs[args.condition_col].astype(str) == cond].iloc[0]
            cache[cond] = condition_drug_descriptor(row, args, fingerprints)
        mask = condition == cond
        descriptors[mask] = cache[cond]
    adata.obsm["drug_descriptor"] = descriptors


def run_biolord_benchmark(args: argparse.Namespace, smiles_by_drug: dict[str, str], method_label: str = "biolord all-pairs") -> None:
    from drug_pair_chemcpa import assign_splits, morgan_fingerprints

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    import biolord

    rng = np.random.default_rng(args.seed)
    np.random.seed(args.seed)

    adata = ad.read_h5ad(args.input)
    adata.obs_names_make_unique()
    if args.cells_per_condition > 0:
        keep = choose_condition_cells(adata.obs, args.condition_col, args.cells_per_condition, args.seed)
        adata = adata[keep].copy()

    for col in [
        args.condition_col, args.batch_col, args.cell_type_col, args.panel_role_col,
        args.drug_a_col, args.drug_b_col, args.category_a_col, args.category_b_col,
    ]:
        if col not in adata.obs:
            raise ValueError(f"Missing required obs column {col!r}")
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
    assign_splits(adata, args, heldout_pairs)  # writes adata.obs["chemcpa_split"] in {train,valid,ood}
    response_scale = standardize_train_features(adata, out, "chemcpa_split")

    singles_obs = adata.obs.loc[adata.obs[args.panel_role_col] == "single"].copy()
    drugs = sorted(set(singles_obs[args.drug_a_col].astype(str)))
    pd.DataFrame({"drug": drugs, "smiles": [smiles_by_drug[d] for d in drugs]}).to_csv(out / "drug_smiles.csv", index=False)
    fingerprint_arr = morgan_fingerprints(drugs, smiles_by_drug, args.fingerprint_bits)
    fingerprints = pd.DataFrame(fingerprint_arr, index=drugs)
    fingerprints.to_csv(out / "drug_morgan_fingerprints.csv")

    attach_drug_descriptor(adata, fingerprints, args)
    adata.obs[args.cell_type_col] = adata.obs[args.cell_type_col].astype("category")
    adata.obs["chemcpa_split"] = adata.obs["chemcpa_split"].astype(str).astype("category")

    biolord.Biolord.setup_anndata(
        adata,
        ordered_attributes_keys=["drug_descriptor"],
        categorical_attributes_keys=[args.cell_type_col],
        retrieval_attribute_key=None,
    )
    model = biolord.Biolord(
        adata,
        n_latent=args.n_latent,
        train_classifiers=False,
        split_key="chemcpa_split",
        train_split="train",
        valid_split="valid",
        test_split="ood",
    )

    t_train = time.time()
    # Same two upstream-bug workarounds as run_biolord_full_new_drug_panel.py
    # (attribute_nn_lr/wd must be explicit scalars; early_stopping_patience
    # is a Trainer-level kwarg, not a plan_kwargs entry) -- see that script's
    # comment for the full explanation, not repeated here.
    model.train(
        max_epochs=args.max_epochs,
        accelerator=args.accelerator,
        batch_size=args.batch_size,
        early_stopping=True,
        early_stopping_patience=args.early_stopping_patience,
        enable_checkpointing=False,
        plan_kwargs={"attribute_nn_lr": 1e-4, "attribute_nn_wd": 1e-4},
    )
    train_seconds = time.time() - t_train

    control_indices = np.where(adata.obs[args.panel_role_col].astype(str).to_numpy() == "control")[0]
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
        row = adata.obs.loc[adata.obs[args.condition_col].astype(str) == condition_id].iloc[0]
        descriptor = condition_drug_descriptor(row, args, fingerprints)
        observed, predicted = observed_and_predicted_response(
            model, adata, condition_id, descriptor, control_indices, args, rng
        )
        drug = str(singles.loc[singles[args.condition_col].astype(str) == condition_id, args.drug_a_col].iloc[0])
        single_rows.append({"condition_id": condition_id, "drug": drug, "response": observed * response_scale})
    single_df = pd.DataFrame(single_rows)
    single_mean: dict[str, np.ndarray] = {}
    for drug, group in single_df.groupby("drug", observed=False):
        single_mean[str(drug)] = np.vstack(group["response"].to_numpy()).mean(axis=0)
    pd.DataFrame(single_mean).T.to_csv(out / "single_drug_observed_response.csv")

    program_names = list(map(str, adata.var_names))
    condition_ids: list[str] = []
    observed_rows: list[np.ndarray] = []
    predicted_rows: list[np.ndarray] = []
    additive_rows: list[np.ndarray] = []
    metadata_rows = []
    for _, row in pair_meta.iterrows():
        condition_id = str(row[args.condition_col])
        drug_a, drug_b = str(row[args.drug_a_col]), str(row[args.drug_b_col])
        if drug_a not in single_mean or drug_b not in single_mean:
            continue
        full_row = adata.obs.loc[adata.obs[args.condition_col].astype(str) == condition_id].iloc[0]
        descriptor = condition_drug_descriptor(full_row, args, fingerprints)
        observed, predicted = observed_and_predicted_response(
            model, adata, condition_id, descriptor, control_indices, args, rng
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

    biolord_metrics = metrics_frame(condition_ids, observed, predicted, metadata)
    additive_metrics = metrics_frame(condition_ids, observed, additive, metadata)
    biolord_metrics.to_csv(out / "prediction_metrics_by_condition.csv", index=False)
    additive_metrics.to_csv(out / "additive_metrics_by_condition.csv", index=False)
    top_residual_programs(condition_ids, program_names, observed, predicted, args.top_n).to_csv(
        out / "top_prediction_residual_programs.csv", index=False
    )

    summary_rows = [
        {"model": "biolord_all_pairs_heldout", **summarize_metrics(biolord_metrics, observed, predicted)},
        {"model": "observed_single_drug_additive_baseline", **summarize_metrics(additive_metrics, observed, additive)},
    ]
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "prediction_metrics_summary.csv", index=False)

    run_summary = {
        "method": method_label,
        "input": args.input,
        "output_dir": str(out),
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "n_heldout_pairs_scored": int(len(condition_ids)),
        "max_epochs": int(args.max_epochs),
        "batch_size": int(args.batch_size),
        "n_latent": int(args.n_latent),
        "seed": int(args.seed),
        "elapsed_seconds": round(time.time() - started, 1),
        "train_seconds": round(train_seconds, 1),
        "summary": summary_rows,
    }
    (out / "summary.json").write_text(json.dumps(run_summary, default=str, indent=2) + "\n")
    print(json.dumps(run_summary, default=str, indent=2))
