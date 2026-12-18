#!/usr/bin/env python3
"""Shared PING (EB) drug-pair implementation: pairs from single-drug effects only.

Called by ``benchmarks/pbmc/run_ping_eb_pbmc_drug_panel.py``. Each drug's
single-drug response (expected matched controls, cells pooled per drug) is shrunk by normal-normal empirical
Bayes (``ping.predict.compute_eb_drug_effects``); a held-out pair is predicted
as the plain sum of its two drugs' EB-shrunk effects (Methods, "Drug-pair
prediction"). No pair data is used in fitting.

Held-out pairs are restricted to those where BOTH drugs have a real
single-drug profile (`scoreable_pair_cids`); a pair with a drug never
profiled alone would otherwise be scored on a partial prediction. On the
PBMC panel every drug has a single, so no pair is excluded.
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
from drug_pair_loco import pooled_matcher
from pbmc_utils import clean_json, dense
from ping.predict import (
    apply_canonical_observed,
    compute_eb_drug_effects,
    condition_summaries,
    metrics_frame,
    summarize_metric_table as summarize_metrics,
    top_residual_programs,
)

CONTROL_PERTURBATION = "ctrl"


def run_eb(args: argparse.Namespace) -> None:
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    adata = ad.read_h5ad(args.input)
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
    program_names = list(map(str, adata.var_names))
    obs = adata.obs.copy()

    control_indices = np.where(role == "control")[0]
    single_cids = sorted(obs.loc[role == "single", args.condition_col].unique())
    pair_cids   = sorted(obs.loc[role == "pair",   args.condition_col].unique())

    X_ctrl = dense(adata.X[control_indices]).astype(np.float64)
    control_mean = X_ctrl.mean(axis=0)
    ctrl_n = float(len(control_indices))

    single_obs = obs.loc[obs[args.panel_role_col] == "single"].drop_duplicates(args.condition_col)
    pair_obs   = obs.loc[obs[args.panel_role_col] == "pair"].drop_duplicates(args.condition_col)
    single_cid_set = {str(r[args.condition_col]): r for _, r in single_obs.iterrows()}
    pair_cid_set   = {str(r[args.condition_col]): r for _, r in pair_obs.iterrows()}

    drugs = sorted(
        d for d in single_obs[args.drug_a_col].astype(str).unique()
        if d and d != CONTROL_PERTURBATION
    )
    drug_to_idx = {d: i for i, d in enumerate(drugs)}

    # --- Single-drug responses: deterministic, pooled per drug, as in the leave-one-combination-out task ---
    # Pooled within-condition variance for the EB sampling variance
    _, pooled_var, _ = condition_summaries(adata, single_cids + pair_cids, args.condition_col)
    matched = pooled_matcher(adata, args, control_indices)

    single_rows = []
    for d in drugs:
        r, n, f = matched(d)
        single_rows.append({"drug": d, "response": r, "n": float(n), "reference_factor": f})

    drug_eb_dict, _, eb_details = compute_eb_drug_effects(single_rows, drugs, pooled_var, ctrl_n)

    # Score only pairs where both drugs have a real single-drug profile
    # (see module docstring).
    scoreable_pair_cids = [
        cid for cid in pair_cids
        if str(pair_cid_set[cid][args.drug_a_col]) in drug_to_idx
        and str(pair_cid_set[cid][args.drug_b_col]) in drug_to_idx
    ]
    print(f"Scoring {len(scoreable_pair_cids)}/{len(pair_cids)} pairs where both drugs have a real single-drug profile.")

    # Predicted pair response: the plain sum of the two EB-shrunk drug effects.
    # (No ridge penalty to choose: with one indicator per drug, GCV cannot
    # identify one.) "+ 0.0" keeps an exactly-zero sum positive-signed.
    predicted_eb = np.vstack([
        drug_eb_dict[str(pair_cid_set[cid][args.drug_a_col])]
        + drug_eb_dict[str(pair_cid_set[cid][args.drug_b_col])]
        + 0.0
        for cid in scoreable_pair_cids
    ])

    # --- Observed pair responses ---
    observed_rows: list[np.ndarray] = []
    pair_meta_rows = []
    for cid in scoreable_pair_cids:
        row = pair_cid_set[cid]
        observed_rows.append(matched("|".join(sorted([str(row[args.drug_a_col]), str(row[args.drug_b_col])])))[0])
        pair_meta_rows.append({
            "condition_id": cid,
            "drug_a": str(row[args.drug_a_col]),
            "drug_b": str(row[args.drug_b_col]),
            "category_a": str(row[args.category_a_col]),
            "category_b": str(row[args.category_b_col]),
            "category_pair": "|".join(sorted([str(row[args.category_a_col]), str(row[args.category_b_col])])),
            "combo_key": "|".join(sorted([str(row[args.drug_a_col]), str(row[args.drug_b_col])])),
        })

    observed = np.vstack(observed_rows)
    metadata = pd.DataFrame(pair_meta_rows)
    condition_ids = scoreable_pair_cids

    observed = apply_canonical_observed(args.canonical_observed, condition_ids, program_names, observed)

    pd.DataFrame(observed, index=condition_ids, columns=program_names).to_csv(out / "observed_response.csv")
    pd.DataFrame(predicted_eb, index=condition_ids, columns=program_names).to_csv(out / "predicted_response.csv")
    pd.DataFrame(observed - predicted_eb, index=condition_ids, columns=program_names).to_csv(
        out / "prediction_residual_response.csv"
    )
    metadata.to_csv(out / "prediction_conditions.csv", index=False)

    eb_metrics = metrics_frame(condition_ids, observed, predicted_eb, metadata)
    eb_metrics.to_csv(out / "prediction_metrics_by_condition.csv", index=False)
    top_residual_programs(condition_ids, program_names, observed, predicted_eb, args.top_n).to_csv(
        out / "top_prediction_residual_programs.csv", index=False
    )

    # Downstream loaders match on this model name.
    model_name = "ping_eb_identity_kernel_additive_all_pairs_heldout"
    summary_rows = [{"model": model_name, **summarize_metrics(eb_metrics, observed, predicted_eb)}]
    pd.DataFrame(summary_rows).to_csv(out / "prediction_metrics_summary.csv", index=False)

    summary = {
        "input": args.input,
        "output_dir": str(out),
        "prediction_model": "eb_shrunk_single_drug_effect_sum",
        "n_drugs": len(drugs),
        "n_train_conditions": len(drugs),
        "n_eval_conditions": len(scoreable_pair_cids),
        "n_total_pair_conditions": len(pair_cids),
        "eb_details": eb_details,
        "elapsed_seconds": round(time.time() - started, 1),
        "canonical_observed": args.canonical_observed,
        "summary": summary_rows,
    }
    (out / "summary.json").write_text(json.dumps(clean_json(summary), indent=2) + "\n")
    print(json.dumps(clean_json(summary), indent=2))
