#!/usr/bin/env python3
"""PING new-drug prediction benchmark on the full PBMC drug-profiling panel.

Uses the core descriptor kernel-ridge predictor (``ping predict new-drug-descriptor``)
over Morgan fingerprints to extrapolate to drugs not seen during training:

  1. Load program-score h5ad and attach metadata (drug assignments, roles).
  2. Compute per-drug single-drug effects for all drugs (training + held-out).
  3. Hold out N drugs (default: same split as run_chemcpa_full_new_drug_panel.py).
  4. Fit kernel ridge on training-drug effects with a Tanimoto fingerprint kernel,
     response-specific GCV alpha selection, and train-mean centering (see --kernel,
     --response-center).
  5. Predict held-out drug effects from the fitted model.
  6. Evaluate predicted vs observed (matched-control-subtracted) responses.

Requires prepare_pbmc_full_new_drug_panel.py output for metadata and fingerprints.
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

from pbmc_utils import clean_json, select_heldout_drugs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "helpers"))
from scenario_summaries import new_drug_scenario_groups, summary_rows as scenario_summary_rows  # noqa: E402
from ping.fit import cell_residual_precision
from ping.predict import (
    build_condition_index,
    build_control_lookup,
    build_observed_pair_responses,
    condition_summaries,
    expected_matched_response,
    fit_pair_model,
    kernel_ridge_predict,
    metrics_frame,
    DEFAULT_ALPHAS,
    parse_alphas,
    top_residual_programs,
)

CONTROL_PERTURBATION = "CONTROL"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="data/pbmc_drug_profiling_ping_program_scores.h5ad",
        help="Program-score h5ad for the full PBMC drug-profiling panel.",
    )
    parser.add_argument(
        "--metadata",
        default="pbmc_drug_profiling_descriptor_inputs/full_panel_descriptor_metadata.csv",
        help="Metadata CSV from prepare_pbmc_full_new_drug_panel.py.",
    )
    parser.add_argument(
        "--fingerprints",
        default="pbmc_drug_profiling_descriptor_inputs/drug_morgan_fingerprints.csv",
        help="Drug Morgan fingerprint CSV from prepare_pbmc_full_new_drug_panel.py.",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--condition-col", default="condition_id",
                        help="obs column in h5ad identifying each condition.")
    parser.add_argument("--metadata-condition-col", default="sample_id",
                        help="Column in metadata CSV to join on h5ad condition_col.")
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
        help="CSV with 'heldout_drug' column (e.g. from run_chemcpa_full_new_drug_panel.py). "
             "Takes precedence over --heldout-drugs and auto-selection.",
    )
    parser.add_argument(
        "--heldout-drugs",
        default="",
        help="Comma-separated drug names to hold out. If omitted, a deterministic split is used.",
    )
    parser.add_argument("--n-heldout-drugs", type=int, default=50)
    parser.add_argument(
        "--n-heldout-pair-drugs",
        type=int,
        default=6,
        help=(
            "Pair-panel drugs to hold out (of 12 total), giving scenario-B (held-out + known partner) and "
            "scenario-C (two held-out drugs) conditions. Takes precedence over --anchor-pair-drug when > "
            "0."
        ),
    )
    parser.add_argument(
        "--anchor-pair-drug",
        default="auto",
        help="Single-drug alternative to --n-heldout-pair-drugs (only used when the latter is 0).",
    )
    parser.add_argument(
        "--alphas",
        default=DEFAULT_ALPHAS,
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument(
        "--kernel",
        choices=["linear", "cosine", "tanimoto"],
        default="tanimoto",
        help="Drug-descriptor kernel for held-out prediction, matching "
             "`ping predict new-drug-descriptor`. Default tanimoto (best on fingerprints).",
    )
    parser.add_argument(
        "--response-center",
        choices=["cv", "train-mean", "none"],
        default="cv",
        help="Centre for the kernel ridge fits (train mean, zero, or cv = the lower leave-one-out "
             "error on training rows), "
             "matching the core descriptor mode.",
    )
    return parser.parse_args()


def attach_metadata(
    adata: ad.AnnData,
    metadata: pd.DataFrame,
    args: argparse.Namespace,
) -> ad.AnnData:
    """Add panel_role, drug_a, drug_b, etc. to adata.obs by joining on condition_col."""
    meta_idx = metadata.set_index(args.metadata_condition_col)
    cond = adata.obs[args.condition_col].astype(str)
    keep = cond.isin(meta_idx.index).to_numpy()
    adata = adata[keep].copy()
    cond = adata.obs[args.condition_col].astype(str)
    for col in [
        args.panel_role_col, args.drug_a_col, args.drug_b_col,
        args.category_a_col, args.category_b_col,
    ]:
        if col in meta_idx.columns:
            adata.obs[col] = cond.map(meta_idx[col]).fillna("").astype(str).to_numpy()
    return adata


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    alphas = parse_alphas(args.alphas)

    # --- Load fingerprints and metadata ---
    fingerprints = pd.read_csv(args.fingerprints, index_col=0)
    fingerprints.index = fingerprints.index.astype(str)
    fp_mat = fingerprints.to_numpy(dtype=float)

    metadata = pd.read_csv(args.metadata).fillna("")
    for col in [args.metadata_condition_col, args.panel_role_col, args.drug_a_col, args.drug_b_col]:
        metadata[col] = metadata[col].astype(str)
    # Restrict to conditions whose drugs have fingerprints. Pair rows are kept
    # too (needed for scenario B/C -- predicting a held-out drug's pair effect,
    # see select_heldout_drugs's docstring).
    fp_drugs = set(fingerprints.index)
    metadata = metadata[
        (metadata[args.panel_role_col] == "control") |
        (
            (metadata[args.panel_role_col] == "single") &
            metadata[args.drug_a_col].isin(fp_drugs)
        ) |
        (
            (metadata[args.panel_role_col] == "pair") &
            metadata[args.drug_a_col].isin(fp_drugs) &
            metadata[args.drug_b_col].isin(fp_drugs)
        )
    ].copy()

    # --- Select held-out drugs ---
    heldout_drugs = select_heldout_drugs(metadata, args)
    heldout_set = set(heldout_drugs)
    pd.DataFrame({"heldout_drug": heldout_drugs}).to_csv(out / "heldout_drugs.csv", index=False)
    print(f"Held-out drugs: {len(heldout_drugs)}")

    # --- Load h5ad and attach metadata ---
    adata = ad.read_h5ad(args.input)
    adata.obs_names_make_unique()
    if args.condition_col not in adata.obs:
        raise ValueError(f"Missing obs column {args.condition_col!r}")
    for col in [args.batch_col, args.cell_type_col]:
        if col not in adata.obs:
            raise ValueError(f"Missing obs column {col!r}")
    adata = attach_metadata(adata, metadata, args)

    role = adata.obs[args.panel_role_col].astype(str).to_numpy()
    control_indices = np.where(role == "control")[0]
    program_names = list(map(str, adata.var_names))
    if len(control_indices) == 0:
        raise ValueError("No control cells found after metadata join")

    # --- Single-drug condition IDs ---
    single_obs = (
        adata.obs.loc[role == "single"]
        .drop_duplicates(args.condition_col)
        .copy()
    )
    single_cids = sorted(single_obs[args.condition_col].astype(str).unique())
    cid_to_drug = {
        str(r[args.condition_col]): str(r[args.drug_a_col])
        for _, r in single_obs.iterrows()
    }
    cid_to_category = {
        str(r[args.condition_col]): str(r[args.category_a_col])
        for _, r in single_obs.iterrows()
        if args.category_a_col in single_obs.columns
    }

    condition_index = build_condition_index(adata.obs, args.condition_col)
    control_lookup = build_control_lookup(adata.obs, control_indices, args.batch_col, args.cell_type_col)

    perturbed_cids = sorted(adata.obs.loc[role != "control", args.condition_col].astype(str).unique())
    _, pooled_var, _ = condition_summaries(adata, perturbed_cids, args.condition_col)
    response_variance: dict[tuple[str, ...], np.ndarray] = {}

    def pooled_response(cids: list[str]) -> np.ndarray:
        """Expected matched-control response of the cells of ``cids`` pooled: deterministic, the ground-truth
        definition of every drug task (``canonical_observed.py``). Its sampling variance, the pooled within-condition
        variance times (1/cells + the matched reference's factor), is kept in ``response_variance``."""
        idx = np.sort(np.concatenate([condition_index[c] for c in cids]))
        r, _, factor = expected_matched_response(
            adata, "_pooled", control_indices, args.condition_col, args.batch_col, args.cell_type_col,
            condition_index={"_pooled": idx}, control_lookup=control_lookup, return_reference_factor=True,
        )
        response_variance[tuple(sorted(cids))] = pooled_var * (1.0 / len(idx) + factor)
        return r

    # Per-drug effect = response of the drug's single-drug cells pooled over its samples: the kernel-ridge training
    # target, and the same quantity used as the held-out observed target below.
    drug_to_cids: dict[str, list[str]] = {}
    for cid in single_cids:
        drug_to_cids.setdefault(cid_to_drug[cid], []).append(cid)
    drugs = sorted(drug_to_cids)
    train_target_dict = {d: pooled_response(cids) for d, cids in drug_to_cids.items()}

    # --- Pair conditions (scenario B/C: a held-out drug's effect in combination) -- observed response of every
    # pair, its cells pooled over the pair's samples; each of its conditions carries that response.
    pair_obs = adata.obs.loc[role == "pair"].drop_duplicates(args.condition_col).copy()
    pair_cids = sorted(pair_obs[args.condition_col].astype(str).unique())
    pair_key = {
        str(r[args.condition_col]): "|".join(sorted([str(r[args.drug_a_col]), str(r[args.drug_b_col])]))
        for _, r in pair_obs.iterrows()
    }
    key_to_cids: dict[str, list[str]] = {}
    for cid in pair_cids:
        key_to_cids.setdefault(pair_key[cid], []).append(cid)
    pooled_pairs = {k: pooled_response(cids) for k, cids in key_to_cids.items()}
    pair_response_rows: dict[str, np.ndarray] = {cid: pooled_pairs[pair_key[cid]] for cid in pair_cids}
    responses_df = (
        pd.DataFrame.from_dict(pair_response_rows, orient="index", columns=program_names)
        if pair_response_rows else pd.DataFrame(columns=program_names)
    )
    metadata_by_cid = metadata.set_index(args.metadata_condition_col)

    # --- Split train / test ---
    train_drugs = sorted(d for d in drugs if d not in heldout_set)
    test_drugs  = sorted(d for d in drugs if d in heldout_set)
    print(f"Training drugs: {len(train_drugs)}, held-out drugs: {len(test_drugs)}")

    if not train_drugs:
        raise ValueError("No training drugs available")
    if not test_drugs:
        raise ValueError("No held-out drugs with responses and fingerprints")

    y_train = np.vstack([train_target_dict[d] for d in train_drugs])
    fp_train = fp_mat[[fingerprints.index.get_loc(d) for d in train_drugs]]
    fp_test  = fp_mat[[fingerprints.index.get_loc(d) for d in test_drugs]]

    # Core descriptor mode (matches `ping predict new-drug-descriptor`): kernel ridge on
    # the chosen drug kernel with response-specific GCV alpha selection and optional
    # train-mean centering. Tanimoto + train-mean substantially outperform a cosine
    # kernel without centering on the held-out drug task.
    single_center_details: dict = {}
    y_test_pred, _, _ = kernel_ridge_predict(
        fp_train, y_train, fp_test, args.kernel, alphas, args.response_center, single_center_details,
    )

    # --- Observed responses of the held-out drugs: the per-drug pooled response, as for training ---
    condition_ids: list[str] = []
    observed_rows: list[np.ndarray] = []
    predicted_rows: list[np.ndarray] = []
    meta_rows: list[dict] = []

    for i, drug in enumerate(test_drugs):
        parts = drug_to_cids[drug]
        condition_id = f"holdout:{drug}__single"
        condition_ids.append(condition_id)
        observed_rows.append(train_target_dict[drug])
        predicted_rows.append(y_test_pred[i])
        meta_rows.append({
            "condition_id": condition_id,
            "heldout_drug": drug,
            "prediction_role": "single",
            "category": cid_to_category.get(parts[0], ""),
            "n_source_conditions": len(parts),
            "combo_key": drug,
        })

    # --- Score pairs involving >=1 held-out drug (scenario B: one held-out
    # drug + one known partner; scenario C: both drugs held out) with PING's pair model shared with every other pair
    # task (ping.predict.pair_model), fit on the pairs where BOTH drugs are non-held-out (disjoint from every target
    # pair scored below) with the training drugs' real single effects; a held-out drug enters with its
    # kernel-predicted single effect and no correction of its own (it appears in no training pair).
    single_responses_train = pd.DataFrame(
        {d: train_target_dict[d] for d in train_drugs}, index=program_names
    ).T
    train_pair_table, train_pair_observed, _, _ = build_observed_pair_responses(
        responses_df, metadata_by_cid, single_responses_train, fingerprints,
    )
    print(f"Pairs used to train the pair model (both drugs seen): {len(train_pair_table)}")

    unified_fit = None
    precision_details = None
    if len(train_pair_table):
        # The pooled Gaussian model's precision (within-condition cell residuals of this panel): the pair model's
        # metric.
        X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
        precision, precision_details = cell_residual_precision(X, adata.obs[args.condition_col].to_numpy())
        pd.DataFrame(precision, index=program_names, columns=program_names).to_csv(out / "precision.csv")
        unified_fit = fit_pair_model(
            {d: train_target_dict[d] for d in train_drugs},
            [(r.drug_a, r.drug_b, train_pair_observed[i]) for i, r in enumerate(train_pair_table.itertuples())],
            single_variance={d: response_variance[tuple(sorted(drug_to_cids[d]))] for d in train_drugs},
            pair_variance=[response_variance[tuple(sorted(key_to_cids[pair_key[str(r.source_condition_id)]]))]
                           for r in train_pair_table.itertuples()],
            precision=precision,
        )
        print(f"Unified pair model: typical retention {unified_fit.typical_retention:.3f}, "
              f"{len(train_pair_table)} training pairs")

    effect_by_drug = dict(train_target_dict)
    for i, drug in enumerate(test_drugs):
        effect_by_drug[drug] = y_test_pred[i]

    pairs_meta = metadata_by_cid.loc[metadata_by_cid[args.panel_role_col] == "pair"]
    n_pair_scored = 0
    for sample_id, prow in pairs_meta.iterrows():
        drug_a, drug_b = str(prow[args.drug_a_col]), str(prow[args.drug_b_col])
        if drug_a not in effect_by_drug or drug_b not in effect_by_drug:
            continue
        drug_seen_count = int(drug_a not in heldout_set) + int(drug_b not in heldout_set)
        if drug_seen_count == 2 or sample_id not in responses_df.index:
            continue  # fully-seen pair (covered by the separate all-pairs/LOCO tasks) or no response computed
        additive_pred = effect_by_drug[drug_a] + effect_by_drug[drug_b]
        prediction = additive_pred
        if unified_fit is not None:
            prediction = unified_fit.predict([(drug_a, drug_b)], single_effects=effect_by_drug)[0]
        condition_id = f"holdout:{sample_id}__pair"
        condition_ids.append(condition_id)
        observed_rows.append(responses_df.loc[sample_id].to_numpy(dtype=float))
        predicted_rows.append(prediction)
        meta_rows.append({
            "condition_id": condition_id,
            "heldout_drug": drug_a if drug_a in heldout_set else drug_b,
            "prediction_role": "pair",
            "category": "",
            "n_source_conditions": 1,
            "combo_key": "|".join(sorted([drug_a, drug_b])),
            "drug_a": drug_a,
            "drug_b": drug_b,
            "drug_seen_count": drug_seen_count,
        })
        n_pair_scored += 1
    print(f"Held-out pair conditions scored: {n_pair_scored}")

    if not condition_ids:
        raise ValueError("No held-out conditions could be scored")

    observed  = np.vstack(observed_rows)
    predicted = np.vstack(predicted_rows)
    pred_meta = pd.DataFrame(meta_rows)

    # --- Save outputs ---
    pd.DataFrame(observed,  index=condition_ids, columns=program_names).to_csv(out / "observed_response.csv")
    pd.DataFrame(predicted, index=condition_ids, columns=program_names).to_csv(out / "predicted_response.csv")
    pd.DataFrame(observed - predicted, index=condition_ids, columns=program_names).to_csv(
        out / "prediction_residual_response.csv"
    )
    pred_meta.to_csv(out / "prediction_conditions.csv", index=False)

    metrics = metrics_frame(condition_ids, observed, predicted, pred_meta)
    metrics.to_csv(out / "prediction_metrics_by_condition.csv", index=False)
    top_residual_programs(condition_ids, program_names, observed, predicted, args.top_n).to_csv(
        out / "top_prediction_residual_programs.csv", index=False
    )

    # "single" = a held-out drug alone, "pair_seen1" = with a training drug, "pair_seen0" = two held-out drugs
    model_name = f"ping_raw_{args.kernel}_kernel_ridge_new_drug_holdout"
    summary_rows = scenario_summary_rows(model_name, metrics, observed, predicted, new_drug_scenario_groups(pred_meta))

    pd.DataFrame(summary_rows).to_csv(out / "prediction_metrics_summary.csv", index=False)

    summary = {
        "input": args.input,
        "metadata": args.metadata,
        "fingerprints": args.fingerprints,
        "output_dir": str(out),
        "n_programs": len(program_names),
        "n_train_drugs": len(train_drugs),
        "n_heldout_drugs": len(test_drugs),
        "n_scored_conditions": len(condition_ids),
        "heldout_drugs": heldout_drugs,
        "response_center": args.response_center,
        "response_center_single": single_center_details,
        "precision": precision_details,
        "n_pair_model_training_pairs": len(train_pair_table),
        "pair_model_fit": None if unified_fit is None else unified_fit.hyperparameters(),
        "elapsed_seconds": round(time.time() - started, 1),
        "summary": summary_rows,
    }
    (out / "summary.json").write_text(json.dumps(clean_json(summary), indent=2) + "\n")
    print(json.dumps(clean_json(summary), indent=2))


if __name__ == "__main__":
    main()
