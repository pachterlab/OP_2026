#!/usr/bin/env python3
"""Shared PING leave-one-combination-out implementation for drug pairs.

Called by ``benchmarks/pbmc/run_ping_loco_pbmc_drug_panel.py``, the thin wrapper
that holds the CLI.

For each unique unordered drug pair (A, B) held out, the model:
  1. Computes single-drug effects from single-drug conditions only (no pair data), EB-shrunk.
     The additive baseline reported alongside is the sum of the unshrunk single-drug responses.
  2. Fits PING's pair model (``ping.predict.pair_model``, shared with genetic perturbations) on the remaining
     pairs and predicts the held-out pair: r_AB = c0 (d_A + d_B) + v_A + v_B, shared retention c0, per-drug
     corrections v (a fractional change along the drug's own effect plus a turn away from it); each pair's noise
     is its measurement variance (the pair response's sampling variance and the two singles' posterior variances)
     plus an estimated unexplained variance; hyperparameters by exact leave-one-pair-out error within each fold. Fit in the
     metric of the pooled Gaussian model's precision, estimated from the input's within-condition cell residuals
     (``ping.fit.cell_residual_precision``; written to precision.csv).
  3. Also reports the plain additive sum.

Responses are deterministic: condition mean minus the expected matched-control mean
(``expected_matched_response``), cells pooled per drug and per pair -- the same ground-truth definition used for
genetic pairs.

Model choices are made within each LOCO fold using only the training pairs, so no held-out pair data leaks in.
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
from pbmc_utils import clean_json
from ping.fit import cell_residual_precision
from ping.predict import (
    apply_canonical_observed,
    build_condition_index,
    build_control_lookup,
    compute_eb_drug_effects,
    condition_summaries,
    expected_matched_response,
    fit_pair_model,
    loco_pair_predictions,
    metrics_frame,
    summarize_metric_table as summarize_metrics,
    top_residual_programs,
)


def _perturbation_key(obs: pd.DataFrame, args: argparse.Namespace) -> np.ndarray:
    """'' for controls, the drug for single-drug cells, 'A|B' (sorted) for pair cells."""
    role = obs[args.panel_role_col].astype(str).to_numpy()
    a = obs[args.drug_a_col].astype(str).to_numpy()
    b = obs[args.drug_b_col].astype(str).to_numpy()
    key = np.where(role == "single", a, np.array(["|".join(sorted([x, y])) for x, y in zip(a, b)], dtype=object))
    return np.where(role == "control", "", key)


def pooled_matcher(adata, args: argparse.Namespace, control_indices: np.ndarray):
    """``matched(key) -> (response, n_cells, reference_factor)``: the expected matched-control response of a
    perturbation ('drug' or 'A|B', drugs sorted), every cell carrying it pooled whatever its sample. The one
    response definition of the drug-pair tasks, with or without training pairs."""
    adata.obs["_perturbation"] = _perturbation_key(adata.obs, args)
    pert_index = build_condition_index(adata.obs, "_perturbation")
    lookup = build_control_lookup(adata.obs, control_indices, args.batch_col, args.cell_type_col)

    def matched(key: str) -> tuple[np.ndarray, int, float]:
        r, idx, f = expected_matched_response(adata, key, control_indices, "_perturbation", args.batch_col,
                                              args.cell_type_col, condition_index=pert_index,
                                              control_lookup=lookup, return_reference_factor=True)
        return r, len(idx), f

    return matched


def run_loco(args: argparse.Namespace) -> None:
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    input_path = str(Path(args.input).resolve())
    adata = ad.read_h5ad(input_path)
    adata.obs_names_make_unique()
    for col in [
        args.condition_col, args.batch_col, args.cell_type_col,
        args.panel_role_col, args.drug_a_col, args.drug_b_col,
        args.category_a_col, args.category_b_col,
    ]:
        if col not in adata.obs:
            raise ValueError(f"Missing required obs column {col!r}")
        adata.obs[col] = adata.obs[col].astype(str)

    role = adata.obs[args.panel_role_col].astype(str).to_numpy()
    control_indices = np.where(role == "control")[0]
    program_names = list(map(str, adata.var_names))
    # The pooled Gaussian model's precision (within-condition cell residuals), the pair model's metric
    X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    precision, precision_details = cell_residual_precision(X, adata.obs[args.condition_col].to_numpy())
    pd.DataFrame(precision, index=program_names, columns=program_names).to_csv(out / "precision.csv")
    matched = pooled_matcher(adata, args, control_indices)

    # --- Single-drug effects (never uses pair data) ---
    singles = (
        adata.obs.loc[
            adata.obs[args.panel_role_col] == "single",
            [args.condition_col, args.drug_a_col, args.category_a_col],
        ]
        .drop_duplicates(args.condition_col)
        .copy()
    )

    all_single_cids = sorted(singles[args.condition_col].astype(str).unique())
    all_pair_cids = sorted(adata.obs.loc[role == "pair", args.condition_col].astype(str).unique())
    _, pooled_var, _ = condition_summaries(adata, all_single_cids + all_pair_cids, args.condition_col)
    ctrl_n = float(len(control_indices))

    single_meta_rows = []
    for drug, group in singles.groupby(args.drug_a_col, observed=False):
        single_meta_rows.append({
            "drug": str(drug),
            "category": str(group[args.category_a_col].iloc[0]),
            "n_single_samples": int(len(group)),
            "sample_ids": ";".join(group[args.condition_col].astype(str)),
        })
    all_drugs = sorted(m["drug"] for m in single_meta_rows)

    single_rows = []
    for drug in all_drugs:
        r, n, f = matched(drug)
        single_rows.append({"drug": drug, "response": r, "n": float(n), "reference_factor": f})

    single_mean, single_variance, eb_details_loco = compute_eb_drug_effects(single_rows, all_drugs, pooled_var,
                                                                            ctrl_n)
    # The additive baseline sums the unshrunk single-drug responses, as in the all-pairs benchmark.
    raw_single = {row["drug"]: row["response"] for row in single_rows}

    single_effects = pd.DataFrame(single_mean, index=program_names).T
    pd.DataFrame(single_meta_rows).to_csv(out / "single_drug_metadata.csv", index=False)
    single_effects.to_csv(out / "single_drug_observed_response.csv")

    # --- Pre-compute all pair condition responses ---
    pair_meta = (
        adata.obs.loc[
            adata.obs[args.panel_role_col] == "pair",
            [args.condition_col, args.drug_a_col, args.drug_b_col,
             args.category_a_col, args.category_b_col],
        ]
        .drop_duplicates(args.condition_col)
        .sort_values(args.condition_col)
    )

    pair_obs: dict[str, tuple[str, str]] = {}
    pair_condition_responses: dict[str, np.ndarray] = {}
    pair_meta_by_cid: dict[str, dict] = {}
    combo_response: dict[tuple[str, str], np.ndarray] = {}
    combo_variance: dict[tuple[str, str], np.ndarray] = {}

    for _, row in pair_meta.iterrows():
        cid = str(row[args.condition_col])
        drug_a = str(row[args.drug_a_col])
        drug_b = str(row[args.drug_b_col])
        if drug_a not in single_mean or drug_b not in single_mean:
            continue
        key = tuple(sorted([drug_a, drug_b]))
        if key not in combo_response:
            r, n, f = matched("|".join(key))
            combo_response[key] = r
            combo_variance[key] = pooled_var * (1.0 / n + f)
        pair_obs[cid] = (drug_a, drug_b)
        pair_condition_responses[cid] = combo_response[key]
        pair_meta_by_cid[cid] = {
            "condition_id": cid,
            "drug_a": drug_a,
            "drug_b": drug_b,
            "category_a": str(row[args.category_a_col]),
            "category_b": str(row[args.category_b_col]),
            "category_pair": "|".join(sorted([str(row[args.category_a_col]), str(row[args.category_b_col])])),
            "combo_key": "|".join(key),
        }

    if not pair_obs:
        raise ValueError("No pair conditions could be scored")

    # --- LOCO: one fold per unique unordered drug combo ---
    combo_to_cids: dict[tuple[str, str], list[str]] = {}
    for cid, (drug_a, drug_b) in pair_obs.items():
        key = tuple(sorted([drug_a, drug_b]))
        combo_to_cids.setdefault(key, []).append(cid)
    combos = sorted(combo_to_cids)
    # one training row per combination (its pooled response)
    triples = [(a, b, combo_response[(a, b)]) for a, b in combos]
    model_inputs = {"single_variance": single_variance, "pair_variance": [combo_variance[c] for c in combos],
                    "precision": precision}
    loco_pred, folds = loco_pair_predictions(single_mean, triples, **model_inputs)
    loco_by_combo = dict(zip(combos, loco_pred))
    full_fit = fit_pair_model(single_mean, triples, **model_inputs)
    pd.DataFrame(full_fit.corrections, index=program_names).T.reindex(all_drugs).to_csv(out / "pair_model_corrections.csv")
    (out / "pair_model_fit.json").write_text(json.dumps(clean_json({
        **full_fit.hyperparameters(), "n_training_pairs": len(triples),
        "note": "fit on all pairs, for interpretation; LOCO predictions refit without each held-out pair"}), indent=2) + "\n")

    condition_ids: list[str] = []
    observed_rows: list[np.ndarray] = []
    interaction_rows: list[np.ndarray] = []   # PING pair-model prediction
    additive_rows: list[np.ndarray] = []       # delta_A + delta_B
    metadata_rows = []
    fold_hyperparameters: list[dict] = []

    for ci, combo_key in enumerate(combos):
        drug_a, drug_b = combo_key
        fold_hyperparameters.append({"combo_key": "|".join(combo_key), **folds[ci]})
        for cid in combo_to_cids[combo_key]:
            condition_ids.append(cid)
            observed_rows.append(pair_condition_responses[cid])
            interaction_rows.append(loco_by_combo[combo_key])
            additive_rows.append(raw_single[drug_a] + raw_single[drug_b])
            metadata_rows.append(pair_meta_by_cid[cid])

    metadata = pd.DataFrame(metadata_rows)
    observed = np.vstack(observed_rows)
    interaction_pred = np.vstack(interaction_rows)
    additive_pred = np.vstack(additive_rows)

    # Override this script's own held-out pair observed values with the
    # cross-method canonical ground truth, if given, so every method is
    # scored against the same observed response.
    observed = apply_canonical_observed(args.canonical_observed, condition_ids, program_names, observed)

    # --- Save outputs ---
    pd.DataFrame(observed, index=condition_ids, columns=program_names).to_csv(out / "observed_response.csv")
    pd.DataFrame(interaction_pred, index=condition_ids, columns=program_names).to_csv(out / "predicted_response.csv")
    pd.DataFrame(observed - interaction_pred, index=condition_ids, columns=program_names).to_csv(
        out / "prediction_residual_response.csv"
    )
    pd.DataFrame(additive_pred, index=condition_ids, columns=program_names).to_csv(
        out / "additive_predicted_response.csv"
    )
    metadata.to_csv(out / "prediction_conditions.csv", index=False)
    pd.DataFrame(fold_hyperparameters).to_csv(out / "pair_model_hyperparameters_by_fold.csv", index=False)

    interaction_metrics = metrics_frame(condition_ids, observed, interaction_pred, metadata)
    additive_metrics = metrics_frame(condition_ids, observed, additive_pred, metadata)
    interaction_metrics.to_csv(out / "prediction_metrics_by_condition.csv", index=False)
    additive_metrics.to_csv(out / "additive_metrics_by_condition.csv", index=False)
    top_residual_programs(condition_ids, program_names, observed, interaction_pred, args.top_n).to_csv(
        out / "top_prediction_residual_programs.csv", index=False
    )

    summary_rows = [
        {
            "model": "ping_eb_pair_model",
            **summarize_metrics(interaction_metrics, observed, interaction_pred),
        },
        {
            "model": "observed_single_drug_additive_baseline",
            **summarize_metrics(additive_metrics, observed, additive_pred),
        },
    ]
    pd.DataFrame(summary_rows).to_csv(out / "prediction_metrics_summary.csv", index=False)

    summary = {
        "input": input_path,
        "output_dir": str(out),
        "prediction_model": "eb_pair_model",
        "response": "expected-matched",
        "precision": precision_details,
        "eb_details": eb_details_loco,
        "n_cells": int(adata.n_obs),
        "n_heldout_pairs_scored": int(len(condition_ids)),
        "n_unique_combos": int(len(combo_to_cids)),
        "n_single_drugs": int(len(single_mean)),
        "elapsed_seconds": round(time.time() - started, 1),
        "canonical_observed": args.canonical_observed,
        "summary": summary_rows,
    }
    (out / "summary.json").write_text(json.dumps(clean_json(summary), indent=2) + "\n")
    print(json.dumps(clean_json(summary), indent=2))
