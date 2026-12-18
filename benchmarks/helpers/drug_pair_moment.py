#!/usr/bin/env python3
"""Shared strict zero-shot moment-scaled PING additivity implementation.

Called by ``benchmarks/pbmc/run_ping_moment_scaled_pbmc_drug_panel.py``.

The model trains only from controls and single-drug responses. Plain
additivity uses delta_A + delta_B for a held-out pair. Moment-scaled
additivity estimates a single global scale from the geometry of the
single-drug response vectors alone (``ping.predict.naive_pair_prediction``,
which internally calls ``ping.predict.moment_scale``):

    scale^2 = 2 E_d ||delta_d||^2 / E_{a<b} ||delta_a + delta_b||^2

If single-drug response vectors have a shared positive component, naive pair
sums have inflated norms relative to independent additive draws. This
method-of-moments scale removes that inflation without using any pair outcomes.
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
from drug_pair_loco import pooled_matcher
from ping.fit import cell_residual_precision
from ping.predict import (
    apply_canonical_observed,
    metrics_frame,
    naive_pair_prediction,
    summarize_metric_table as summarize_metrics,
    top_residual_programs,
)


def run_moment(args: argparse.Namespace, model_name: str = "ping_moment_scaled_additive_heldout") -> None:
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    adata = ad.read_h5ad(args.input)
    adata.obs_names_make_unique()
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

    role = adata.obs[args.panel_role_col].astype(str).to_numpy()
    control_indices = np.where(role == "control")[0]
    # Responses are deterministic and pooled per drug / per pair, as in the leave-one-combination-out task.
    matched = pooled_matcher(adata, args, control_indices)
    singles = (
        adata.obs.loc[
            adata.obs[args.panel_role_col] == "single",
            [args.condition_col, args.drug_a_col, args.category_a_col],
        ]
        .drop_duplicates(args.condition_col)
        .copy()
    )

    single_mean = {}
    single_meta_rows = []
    for drug, group in singles.groupby(args.drug_a_col, observed=False):
        single_mean[str(drug)] = matched(str(drug))[0]
        single_meta_rows.append(
            {
                "drug": str(drug),
                "category": str(group[args.category_a_col].iloc[0]),
                "n_single_samples": int(len(group)),
                "sample_ids": ";".join(group[args.condition_col].astype(str)),
            }
        )
    program_names = list(map(str, adata.var_names))
    single_effects = pd.DataFrame(single_mean).T
    single_effects.columns = program_names

    pd.DataFrame(single_meta_rows).to_csv(out / "single_drug_metadata.csv", index=False)
    single_effects.to_csv(out / "single_drug_observed_response.csv")
    # moment_scale.json is written below, once the naive_pair_prediction
    # call (which computes the scale factor as a byproduct) has run --
    # the scale is computed only once.

    pair_meta = (
        adata.obs.loc[
            adata.obs[args.panel_role_col] == "pair",
            [args.condition_col, args.drug_a_col, args.drug_b_col, args.category_a_col, args.category_b_col],
        ]
        .drop_duplicates(args.condition_col)
        .sort_values(args.condition_col)
    )

    condition_ids: list[str] = []
    observed_rows: list[np.ndarray] = []
    metadata_rows = []
    for _, row in pair_meta.iterrows():
        condition_id = str(row[args.condition_col])
        drug_a = str(row[args.drug_a_col])
        drug_b = str(row[args.drug_b_col])
        if drug_a not in single_mean or drug_b not in single_mean:
            continue
        observed = matched("|".join(sorted([drug_a, drug_b])))[0]

        condition_ids.append(condition_id)
        observed_rows.append(observed)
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

    observed = apply_canonical_observed(args.canonical_observed, condition_ids, program_names, observed)

    # Naive-sum-plus-moment-scale prediction goes through the shared
    # package function (ping.predict.naive_pair_prediction). Every pair
    # reaching this point already
    # passed the "both drugs in single_mean" filter above, so
    # naive_pair_prediction's own eligibility re-check is a no-op;
    # its returned order is re-aligned to condition_ids
    # explicitly via .loc rather than assumed.
    pairs_df = pd.DataFrame({
        "pair_id": metadata["condition_id"].to_numpy(),
        "entity_a": metadata["drug_a"].to_numpy(),
        "entity_b": metadata["drug_b"].to_numpy(),
    })
    # Moment scale in the metric of the pooled Gaussian model's precision (within-condition cell residuals), the
    # same metric as the pair model.
    X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    precision, precision_details = cell_residual_precision(X, adata.obs[args.condition_col].to_numpy())
    pd.DataFrame(precision, index=program_names, columns=program_names).to_csv(out / "precision.csv")
    scaled_df, scale_details = naive_pair_prediction(single_effects, pairs_df, precision)
    scale_details = {**scale_details, "precision": precision_details}
    scale = scale_details["moment_scale"]
    (out / "moment_scale.json").write_text(json.dumps(clean_json(scale_details), indent=2) + "\n")
    scaled = scaled_df.loc[condition_ids].to_numpy(dtype=float)
    additive = scaled / scale

    pd.DataFrame(observed, index=condition_ids, columns=program_names).to_csv(out / "observed_response.csv")
    pd.DataFrame(scaled, index=condition_ids, columns=program_names).to_csv(out / "predicted_response.csv")
    pd.DataFrame(observed - scaled, index=condition_ids, columns=program_names).to_csv(
        out / "prediction_residual_response.csv"
    )
    pd.DataFrame(additive, index=condition_ids, columns=program_names).to_csv(out / "additive_predicted_response.csv")
    metadata.to_csv(out / "prediction_conditions.csv", index=False)

    scaled_metrics = metrics_frame(condition_ids, observed, scaled, metadata)
    additive_metrics = metrics_frame(condition_ids, observed, additive, metadata)
    scaled_metrics.to_csv(out / "prediction_metrics_by_condition.csv", index=False)
    additive_metrics.to_csv(out / "additive_metrics_by_condition.csv", index=False)
    top_residual_programs(condition_ids, program_names, observed, scaled, args.top_n).to_csv(
        out / "top_prediction_residual_programs.csv", index=False
    )

    summary_rows = [
        {
            "model": model_name,
            **summarize_metrics(scaled_metrics, observed, scaled),
        },
        {"model": "observed_single_drug_additive_baseline", **summarize_metrics(additive_metrics, observed, additive)},
    ]
    pd.DataFrame(summary_rows).to_csv(out / "prediction_metrics_summary.csv", index=False)

    summary = {
        "input": args.input,
        "output_dir": str(out),
        "prediction_model": "strict_zero_shot_moment_scaled_single_drug_additivity",
        "n_cells": int(adata.n_obs),
        "n_train_cells": int((role != "pair").sum()),
        "n_heldout_pair_cells": int((role == "pair").sum()),
        "n_heldout_pairs_scored": int(len(condition_ids)),
        "n_single_drugs": int(len(single_mean)),
        **scale_details,
        "elapsed_seconds": round(time.time() - started, 1),
        "canonical_observed": args.canonical_observed,
        "summary": summary_rows,
    }
    (out / "summary.json").write_text(json.dumps(clean_json(summary), indent=2) + "\n")
    print(json.dumps(clean_json(summary), indent=2))
