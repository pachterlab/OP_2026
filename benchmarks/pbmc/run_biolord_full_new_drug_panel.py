#!/usr/bin/env python3
"""Run biolord on the full PBMC drug-profiling new-drug benchmark.

biolord analogue of run_chemcpa_full_new_drug_panel.py -- same raw-count
gene-space input, same held-out-drug set (via --heldout-drugs-file,
required for a real comparison), same output contract
(observed_response.csv/predicted_response.csv/prediction_metrics_by_
condition.csv/prediction_metrics_summary.csv/summary.json), same
Morgan-fingerprint drug representation. Reuses chemCPA's own non-model-
specific helpers directly (attach_metadata/assign_new_drug_splits/
read_fingerprints/read_metadata) rather than duplicating them -- only the
model itself and the fingerprint encoding differ.

Representation difference from chemCPA (a real design choice, not an
oversight): chemCPA encodes a drug as a one-hot index into a frozen
nn.Embedding(fingerprint_table) -- the model internally multiplies the
(possibly multi-hot, for pairs) index vector through the embedding table to
get the summed fingerprint. biolord's `ordered_attributes_keys` mechanism
instead expects the actual continuous attribute value directly in
`adata.obsm`, with no internal lookup table -- so this script computes the
summed real Morgan fingerprint per condition explicitly
(`condition_drug_descriptor`) and stores it in `adata.obsm['drug_descriptor']`,
which is mathematically the same representation chemCPA's embedding
multiplication produces, just computed outside the model instead of inside
it.

Split-key convention: biolord.Biolord's constructor defaults are
train_split='train', valid_split='test', test_split='ood' -- this script
passes valid_split='valid' explicitly (matching the label chemCPA's reused
assign_new_drug_splits already produces) rather than renaming that column,
to avoid a second split-assignment implementation.

Usage:
  conda activate biolord   # biolord needs its own env: its scvi-tools
                            # pulls in a jax/flax stack
  python benchmarks/pbmc/run_biolord_full_new_drug_panel.py \\
      --heldout-drugs-file results/pbmc_ping_new_drug_cvc_unified/seed0/heldout_drugs.csv \\
      --output-dir results/pbmc_biolord_new_drug_genespace/seed0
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

from pbmc_utils import choose_condition_cells, dense, select_heldout_drugs, standardize_train_features

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "helpers"))
from scenario_summaries import role_groups, summary_rows as scenario_summary_rows  # noqa: E402
from ping.predict import (
    matched_control_indices,
    metrics_frame,
    top_residual_programs,
)
from run_chemcpa_full_new_drug_panel import (
    attach_metadata,
    assign_new_drug_splits,
    normalize_raw_counts,
    read_fingerprints,
    read_metadata,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/drug_profiling_raw_counts.h5ad")
    parser.add_argument(
        "--metadata",
        default="pbmc_drug_profiling_descriptor_inputs/full_panel_descriptor_metadata.csv",
    )
    parser.add_argument(
        "--fingerprints",
        default="pbmc_drug_profiling_descriptor_inputs/drug_morgan_fingerprints.csv",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--condition-col", default="condition_id")
    parser.add_argument("--metadata-condition-col", default="sample_id")
    parser.add_argument("--batch-col", default="batch_match")
    parser.add_argument("--cell-type-col", default="cell_type_coarse")
    parser.add_argument("--panel-role-col", default="panel_role")
    parser.add_argument("--drug-a-col", default="drug_a")
    parser.add_argument("--drug-b-col", default="drug_b")
    parser.add_argument("--category-a-col", default="drug_category_a")
    parser.add_argument("--category-b-col", default="drug_category_b")
    parser.add_argument(
        "--heldout-drugs-file",
        default="",
        help="CSV with 'heldout_drug' column -- REQUIRED for a real comparison against PING/chemCPA/"
             "ARC-STATE (e.g. results/pbmc_ping_new_drug_cvc_unified/seed{s}/heldout_drugs.csv). "
             "Falls back to auto-selection (a DIFFERENT held-out set) if omitted -- do not report numbers "
             "from that fallback as comparable to the other methods.",
    )
    parser.add_argument("--heldout-drugs", default="")
    parser.add_argument("--n-heldout-drugs", type=int, default=20)
    parser.add_argument("--n-heldout-pair-drugs", type=int, default=6)
    parser.add_argument("--anchor-pair-drug", default="auto")
    parser.add_argument("--cells-per-condition", type=int, default=40)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--n-latent", type=int, default=32)
    parser.add_argument("--early-stopping-patience", type=int, default=20)
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument(
        "--accelerator", default="auto",
        help="'cpu', 'gpu', or 'auto' (scvi-tools/lightning convention).",
    )
    return parser.parse_args()


def condition_drug_descriptor(row: pd.Series, args: argparse.Namespace, fingerprints: pd.DataFrame) -> np.ndarray:
    """Summed real fingerprint (not a one-hot index -- see module docstring)."""
    out = np.zeros(fingerprints.shape[1], dtype=np.float32)
    role = str(row[args.panel_role_col])
    if role == "single":
        out += fingerprints.loc[str(row[args.drug_a_col])].to_numpy(dtype=np.float32)
    elif role == "pair":
        out += fingerprints.loc[str(row[args.drug_a_col])].to_numpy(dtype=np.float32)
        out += fingerprints.loc[str(row[args.drug_b_col])].to_numpy(dtype=np.float32)
    return out


def attach_drug_descriptor(adata: ad.AnnData, metadata: pd.DataFrame, fingerprints: pd.DataFrame, args: argparse.Namespace) -> None:
    meta_by_condition = metadata.set_index(args.metadata_condition_col)
    descriptor_dim = fingerprints.shape[1]
    descriptors = np.zeros((adata.n_obs, descriptor_dim), dtype=np.float32)
    condition = adata.obs[args.condition_col].astype(str).to_numpy()
    cache: dict[str, np.ndarray] = {}
    for cond in np.unique(condition):
        if cond not in cache:
            row = meta_by_condition.loc[cond]
            cache[cond] = condition_drug_descriptor(row, args, fingerprints)
        mask = condition == cond
        descriptors[mask] = cache[cond]
    adata.obsm["drug_descriptor"] = descriptors


def observed_and_predicted_response(
    model,
    adata: ad.AnnData,
    condition_id: str,
    descriptor: np.ndarray,
    control_indices: np.ndarray,
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Predicts the counterfactual expression of matched control cells under a
    new (held-out) drug descriptor.

    Deliberately bypasses ``Biolord.compute_prediction_adata``: its
    internal ``_compute_prediction`` only supports
    enumerating over CATEGORICAL attributes
    (``self.categorical_attributes_map[attribute_]``, and it treats
    ``adata.obs[attribute_]`` as a plain categorical `pd.Index` regardless of
    whether the attribute was registered as ordered or categorical) --
    passing our continuous ``drug_descriptor`` ordered attribute as a
    ``target_attributes`` entry raises `KeyError` immediately
    (`self.categorical_attributes_map` has no such key). This replicates
    exactly what that method does internally for the categorical case, one
    level down: build the source cells' tensor dict via ``get_dataset``,
    override just the ``drug_descriptor`` entry with the target value
    broadcast across all source cells via ``biolord.ul.repeat_n`` (the same
    helper `_compute_prediction` itself uses), and call
    ``model.module.get_expression`` directly. Every other attribute (notably
    the source cells' own real ``cell_type_coarse`` categorical value) is
    left untouched, matching the intended "shift this control cell's drug
    identity only" counterfactual semantics.
    """
    import torch
    from biolord._utils import repeat_n  # biolord.ul is a module-attribute alias for this, not an importable path

    target_indices = np.where(adata.obs[args.condition_col].astype(str).to_numpy() == condition_id)[0]
    if len(target_indices) == 0:
        raise ValueError(f"No cells available for condition {condition_id!r}")
    ctrl_indices = matched_control_indices(adata.obs, target_indices, control_indices, args.batch_col, args.cell_type_col, rng)

    source = adata[ctrl_indices].copy()
    dataset = model.get_dataset(source)
    target_tensor = torch.as_tensor(descriptor, dtype=torch.float32)
    dataset["drug_descriptor"] = repeat_n(target_tensor, len(ctrl_indices), device=model.device)
    mus, _ = model.module.get_expression(dataset)
    predicted = mus.detach().cpu().numpy().astype(np.float32)

    target = dense(adata.X[target_indices]).astype(np.float32)
    control = dense(adata.X[ctrl_indices]).astype(np.float32)
    return target.mean(axis=0) - control.mean(axis=0), predicted.mean(axis=0) - control.mean(axis=0)


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    import biolord

    rng = np.random.default_rng(args.seed)
    np.random.seed(args.seed)

    fingerprints = read_fingerprints(args.fingerprints)
    metadata = read_metadata(args, fingerprints)
    heldout_drugs = select_heldout_drugs(metadata, args)
    heldout_set = set(heldout_drugs)

    adata = ad.read_h5ad(args.input)
    adata.obs_names_make_unique()
    normalize_raw_counts(adata, target_sum=1e4)
    adata = attach_metadata(adata, metadata, args)
    if args.cells_per_condition > 0:
        keep = choose_condition_cells(adata.obs, args.condition_col, args.cells_per_condition, args.seed)
        adata = adata[keep].copy()

    ood_conditions = assign_new_drug_splits(adata, metadata, heldout_set, args)
    response_scale = standardize_train_features(adata, out, "chemcpa_split")
    attach_drug_descriptor(adata, metadata, fingerprints, args)
    adata.obs[args.cell_type_col] = adata.obs[args.cell_type_col].astype("category")
    adata.obs["chemcpa_split"] = adata.obs["chemcpa_split"].astype(str).astype("category")

    pd.DataFrame({"heldout_drug": heldout_drugs}).to_csv(out / "heldout_drugs.csv", index=False)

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
    # early_stopping_patience is a scvi-tools TrainRunner/Trainer-level kwarg
    # (reaches pytorch_lightning's EarlyStopping callback), NOT a
    # biolordTrainingPlan param -- passing it via plan_kwargs raises
    # TypeError (biolordTrainingPlan.__init__ has no such argument).
    #
    # attribute_nn_lr/attribute_nn_wd MUST be passed as explicit scalars
    # (not left at their None default), working around an upstream bug
    # in biolordTrainingPlan.__init__ (PyPI 0.0.3 release and GitHub main):
    # when left None, it builds `self.attribute_nn_lr = {...: self.latent_lr
    # ...}` BEFORE `self.latent_lr` is ever assigned a few lines later in the
    # same __init__, raising AttributeError unconditionally on default
    # settings. Passing a scalar routes to the `else` branch instead, which
    # never touches self.latent_lr and reproduces the class's own intended
    # default semantics (each attribute network's LR/WD equal to the shared
    # latent LR/WD) without hitting the buggy branch.
    model.train(
        max_epochs=args.max_epochs,
        accelerator=args.accelerator,
        batch_size=args.batch_size,
        early_stopping=True,
        early_stopping_patience=args.early_stopping_patience,
        plan_kwargs={"attribute_nn_lr": 1e-4, "attribute_nn_wd": 1e-4},
    )
    train_seconds = time.time() - t_train

    meta_by_condition = metadata.set_index(args.metadata_condition_col)
    present_conditions = set(adata.obs[args.condition_col].astype(str).unique())
    control_indices = np.where(adata.obs[args.panel_role_col].astype(str).to_numpy() == "control")[0]
    program_names = list(map(str, adata.var_names))

    condition_ids: list[str] = []
    observed_rows: list[np.ndarray] = []
    predicted_rows: list[np.ndarray] = []
    metadata_rows: list[dict[str, object]] = []

    single_meta = metadata.loc[
        (metadata[args.panel_role_col] == "single")
        & metadata[args.drug_a_col].isin(heldout_set)
        & metadata[args.metadata_condition_col].isin(present_conditions)
    ].copy()
    for drug, group in single_meta.groupby(args.drug_a_col, observed=False):
        observed_group, predicted_group, source_ids = [], [], []
        for _, row in group.sort_values(args.metadata_condition_col).iterrows():
            source_condition = str(row[args.metadata_condition_col])
            descriptor = condition_drug_descriptor(row, args, fingerprints)
            observed, predicted = observed_and_predicted_response(
                model, adata, source_condition, descriptor, control_indices, args, rng
            )
            observed_group.append(observed * response_scale)
            predicted_group.append(predicted * response_scale)
            source_ids.append(source_condition)
        if not observed_group:
            continue
        condition_id = f"holdout:{drug}__single"
        condition_ids.append(condition_id)
        observed_rows.append(np.vstack(observed_group).mean(axis=0))
        predicted_rows.append(np.vstack(predicted_group).mean(axis=0))
        metadata_rows.append(
            {
                "condition_id": condition_id,
                "source_condition_id": ";".join(source_ids),
                "prediction_role": "single",
                "heldout_drug": str(drug),
                "known_partner": "",
                "drug_a": str(drug),
                "drug_b": "",
                "category_a": str(group[args.category_a_col].iloc[0]),
                "category_b": "",
                "category_pair": "",
                "combo_key": str(drug),
                "n_source_conditions": int(len(source_ids)),
                "n_heldout_components": 1,
            }
        )

    pair_meta = metadata.loc[
        (metadata[args.panel_role_col] == "pair")
        & metadata[args.metadata_condition_col].isin(present_conditions)
        & (metadata[args.drug_a_col].isin(heldout_set) | metadata[args.drug_b_col].isin(heldout_set))
    ].copy()
    for _, row in pair_meta.sort_values(args.metadata_condition_col).iterrows():
        source_condition = str(row[args.metadata_condition_col])
        drug_a, drug_b = str(row[args.drug_a_col]), str(row[args.drug_b_col])
        held_components = [drug for drug in [drug_a, drug_b] if drug in heldout_set]
        if not held_components:
            continue
        descriptor = condition_drug_descriptor(row, args, fingerprints)
        observed, predicted = observed_and_predicted_response(
            model, adata, source_condition, descriptor, control_indices, args, rng
        )
        observed, predicted = observed * response_scale, predicted * response_scale
        for heldout_drug in held_components:
            known_partner = drug_b if heldout_drug == drug_a else drug_a
            condition_id = f"holdout:{heldout_drug}__pair:{source_condition}"
            condition_ids.append(condition_id)
            observed_rows.append(observed)
            predicted_rows.append(predicted)
            metadata_rows.append(
                {
                    "condition_id": condition_id,
                    "source_condition_id": source_condition,
                    "prediction_role": "pair",
                    "heldout_drug": heldout_drug,
                    "known_partner": known_partner if known_partner not in heldout_set else "",
                    "drug_a": drug_a,
                    "drug_b": drug_b,
                    "category_a": str(row[args.category_a_col]),
                    "category_b": str(row[args.category_b_col]),
                    "category_pair": "|".join(sorted([str(row[args.category_a_col]), str(row[args.category_b_col])])),
                    "combo_key": "|".join(sorted([drug_a, drug_b])),
                    "n_source_conditions": 1,
                    "n_heldout_components": int(len(held_components)),
                }
            )

    if not condition_ids:
        raise ValueError("No held-out conditions could be scored")

    observed = np.vstack(observed_rows)
    predicted = np.vstack(predicted_rows)
    prediction_metadata = pd.DataFrame(metadata_rows)
    pd.DataFrame(observed, index=condition_ids, columns=program_names).to_csv(out / "observed_response.csv")
    pd.DataFrame(predicted, index=condition_ids, columns=program_names).to_csv(out / "predicted_response.csv")
    pd.DataFrame(observed - predicted, index=condition_ids, columns=program_names).to_csv(
        out / "prediction_residual_response.csv"
    )
    prediction_metadata.to_csv(out / "prediction_conditions.csv", index=False)

    metrics = metrics_frame(condition_ids, observed, predicted, prediction_metadata)
    metrics.to_csv(out / "prediction_metrics_by_condition.csv", index=False)
    top_residual_programs(condition_ids, program_names, observed, predicted, args.top_n).to_csv(
        out / "top_prediction_residual_programs.csv", index=False
    )

    summary_rows = scenario_summary_rows("biolord new-drug holdout", metrics, observed, predicted, role_groups(metrics))
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "prediction_metrics_summary.csv", index=False)

    run_summary = {
        "method": "biolord new-drug holdout",
        "input": args.input,
        "metadata": args.metadata,
        "fingerprints": args.fingerprints,
        "heldout_drugs_file": args.heldout_drugs_file,
        "output_dir": str(out),
        "n_cells": int(adata.n_obs),
        "n_programs": int(adata.n_vars),
        "n_heldout_drugs": int(len(heldout_drugs)),
        "heldout_drugs": heldout_drugs,
        "n_ood_conditions": int(len(ood_conditions)),
        "max_epochs": int(args.max_epochs),
        "elapsed_seconds": round(time.time() - started, 1),
        "train_seconds": round(train_seconds, 1),
        "batch_size": int(args.batch_size),
        "n_latent": int(args.n_latent),
        "summary": summary_rows,
    }
    (out / "summary.json").write_text(json.dumps(run_summary, default=str, indent=2) + "\n")
    print(json.dumps(run_summary, default=str, indent=2))


if __name__ == "__main__":
    main()
