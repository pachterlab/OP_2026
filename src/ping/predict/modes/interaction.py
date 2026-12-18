"""ping predict interaction mode(s)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ping.metrics import (
    clean_json,
    require_finite,
)
from ..conditions import (
    aggregate_single_drug_responses,
    mean_row_variance,
    read_pair_metadata,
    read_response_variance,
    single_drug_variances,
)
from ..interactions import build_pair_interaction_dataset, pair_design_matrix
from ..reporting import (
    metrics_frame,
    read_matrix,
    read_precision,
    summarize_metric_table,
    top_abs_programs,
    top_residual_programs,
)
from ..pair_model import fit_pair_model, loco_pair_predictions


def _pair_model_departures(
    responses: pd.DataFrame,
    variance: pd.DataFrame,
    metadata: pd.DataFrame,
    pair_table: pd.DataFrame,
    observed: np.ndarray,
    additive: np.ndarray,
    cv: str,
    precision: np.ndarray,
) -> tuple[np.ndarray, pd.DataFrame, np.ndarray, dict, dict]:
    """PING's pair model (ping.predict.pair_model) on the panel's pairs.

    Each combination is one training pair (its conditions' mean response). Returns the predicted departure from the
    additive sum per pair condition under ``cv``, the hyperparameters chosen per fold, the full-fit departure, the
    full-fit per-drug corrections, and the full-fit summary."""
    single_responses, single_details = aggregate_single_drug_responses(responses, metadata)
    single_effects = {str(d): single_responses.loc[d].to_numpy(dtype=float) for d in single_responses.index}
    single_variance = single_drug_variances(variance, single_details)
    combo_keys = pair_table["combo_key"].astype(str).to_numpy()
    combos = list(dict.fromkeys(combo_keys))
    if cv == "leave-one-pair-out" and len(combos) != len(combo_keys):
        raise ValueError("the pair model fits one row per combination; with repeated combinations use "
                         "--cv leave-one-combination-out")
    rows_by_combo = {c: np.flatnonzero(combo_keys == c) for c in combos}
    triples, pair_variance = [], []
    for c in combos:
        first = pair_table.iloc[rows_by_combo[c][0]]
        triples.append((str(first["drug_a"]), str(first["drug_b"]), observed[rows_by_combo[c]].mean(axis=0)))
        pair_variance.append(mean_row_variance(
            variance, pair_table["condition_id"].iloc[rows_by_combo[c]].astype(str).tolist()))
    model_inputs = {"single_variance": single_variance, "pair_variance": pair_variance, "precision": precision}
    if len(triples) < 4 and cv != "fit-all":
        raise ValueError("held-out pair-model prediction requires at least four combinations")

    full = fit_pair_model(single_effects, triples, **model_inputs)
    full_by_combo = dict(zip(combos, full.predict([(a, b) for a, b, _ in triples])))
    if cv == "fit-all":
        pred_by_combo = full_by_combo
        fold_rows = [{"fold": "fit_all", **full.hyperparameters()}]
    else:
        loco, folds = loco_pair_predictions(single_effects, triples, **model_inputs)
        pred_by_combo = dict(zip(combos, loco))
        fold_rows = [{"fold": c, **hyper} for c, hyper in zip(combos, folds)]
    predicted = np.vstack([pred_by_combo[c] for c in combo_keys]) - additive
    fitted_full = np.vstack([full_by_combo[c] for c in combo_keys]) - additive
    details = {**full.hyperparameters(), "n_training_combinations": len(triples)}
    return predicted, pd.DataFrame(fold_rows), fitted_full, full.corrections, details


def run_interaction_pairs(args: argparse.Namespace) -> dict:
    responses = read_matrix(args.responses)
    metadata = read_pair_metadata(args.panel_h5ad, args.pair_metadata)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    program_names = responses.columns.astype(str).tolist()
    precision = read_precision(args.precision, program_names)
    variance = read_response_variance(args.response_variance, responses)
    pair_table, single_details, observed, additive, observed_interaction = build_pair_interaction_dataset(
        responses,
        metadata,
    )
    condition_ids = pair_table["condition_id"].astype(str).tolist()
    _, drugs = pair_design_matrix(pair_table)
    predicted_interaction, fold_alphas, fitted_interaction_full, corrections, pair_model_details = (
        _pair_model_departures(responses, variance, metadata, pair_table, observed, additive, args.cv, precision)
    )
    interaction_predicted = additive + predicted_interaction
    model_label = f"pair_model_{args.cv}"

    additive_metrics = metrics_frame(condition_ids, observed, additive, pair_table)
    interaction_metrics = metrics_frame(condition_ids, observed, interaction_predicted, pair_table)
    metrics = additive_metrics.copy()
    rename = {
        column: f"additive_{column}"
        for column in [
            "observed_norm",
            "predicted_norm",
            "residual_norm",
            "cosine_observed_predicted",
            "rmse",
            "relative_residual_norm",
            "r2_over_programs",
        ]
    }
    metrics = metrics.rename(columns=rename)
    interaction_subset = interaction_metrics[
        [
            "condition_id",
            "predicted_norm",
            "residual_norm",
            "cosine_observed_predicted",
            "rmse",
            "relative_residual_norm",
            "r2_over_programs",
        ]
    ].rename(
        columns={
            "predicted_norm": "interaction_predicted_norm",
            "residual_norm": "interaction_residual_norm",
            "cosine_observed_predicted": "interaction_cosine_observed_predicted",
            "rmse": "interaction_rmse",
            "relative_residual_norm": "interaction_relative_residual_norm",
            "r2_over_programs": "interaction_r2_over_programs",
        }
    )
    metrics = metrics.merge(interaction_subset, on="condition_id", how="left")
    improvement = metrics["interaction_rmse"] - metrics["additive_rmse"]
    metrics["rmse_improvement_from_interaction"] = -improvement
    metrics["cosine_improvement_from_interaction"] = (
        metrics["interaction_cosine_observed_predicted"] - metrics["additive_cosine_observed_predicted"]
    )

    zero = np.zeros(len(program_names))
    drug_effects = pd.DataFrame([corrections.get(d, zero) for d in drugs], index=drugs, columns=program_names)
    (out_dir / "pair_model_fit.json").write_text(json.dumps(clean_json(pair_model_details), indent=2) + "\n")
    require_finite("full interaction fit", fitted_interaction_full)

    pair_table.to_csv(out_dir / "prediction_conditions.csv", index=False)
    single_details.to_csv(out_dir / "single_drug_metadata.csv", index=False)
    pd.DataFrame(observed, index=condition_ids, columns=program_names).to_csv(out_dir / "observed_response.csv")
    pd.DataFrame(additive, index=condition_ids, columns=program_names).to_csv(
        out_dir / "additive_predicted_response.csv"
    )
    pd.DataFrame(interaction_predicted, index=condition_ids, columns=program_names).to_csv(
        out_dir / "interaction_predicted_response.csv"
    )
    pd.DataFrame(observed_interaction, index=condition_ids, columns=program_names).to_csv(
        out_dir / "observed_interaction_residual.csv"
    )
    pd.DataFrame(predicted_interaction, index=condition_ids, columns=program_names).to_csv(
        out_dir / "predicted_interaction_residual.csv"
    )
    pd.DataFrame(fitted_interaction_full, index=condition_ids, columns=program_names).to_csv(
        out_dir / "fitted_interaction_residual_full_model.csv"
    )
    # per-drug corrections v_d of the pair model
    drug_effects.to_csv(out_dir / "interaction_drug_effects.csv")
    fold_alphas.to_csv(out_dir / "selected_alphas_by_fold.csv", index=False)
    metrics.to_csv(out_dir / "prediction_metrics_by_condition.csv", index=False)
    top_abs_programs(
        condition_ids,
        program_names,
        observed_interaction,
        args.top_n,
        "observed_interaction",
    ).to_csv(out_dir / "top_observed_interaction_programs.csv", index=False)
    top_residual_programs(
        condition_ids,
        program_names,
        observed,
        interaction_predicted,
        args.top_n,
    ).to_csv(out_dir / "top_prediction_residual_programs.csv", index=False)

    additive_summary = summarize_metric_table(additive_metrics, observed, additive)
    interaction_summary = summarize_metric_table(interaction_metrics, observed, interaction_predicted)
    residual_metrics = metrics_frame(condition_ids, observed_interaction, predicted_interaction, pair_table)
    residual_summary = summarize_metric_table(residual_metrics, observed_interaction, predicted_interaction)

    summary_rows = [
        {"model": "additive_baseline", **additive_summary},
        {"model": model_label, **interaction_summary},
        {"model": f"{model_label}_departure_only", **residual_summary},
    ]
    pd.DataFrame(summary_rows).to_csv(out_dir / "prediction_metrics_summary.csv", index=False)

    category_rows = []
    for category_pair, group in metrics.groupby("category_pair", observed=False):
        idx = group.index.to_numpy()
        add_summary = summarize_metric_table(additive_metrics.iloc[idx], observed[idx], additive[idx])
        int_summary = summarize_metric_table(interaction_metrics.iloc[idx], observed[idx], interaction_predicted[idx])
        category_rows.append({"category_pair": category_pair, "model": "additive_baseline", **add_summary})
        category_rows.append(
            {
                "category_pair": category_pair,
                "model": model_label,
                **int_summary,
            }
        )
    pd.DataFrame(category_rows).to_csv(out_dir / "prediction_metrics_by_category_pair.csv", index=False)

    summary = {
        "method": args.method_label,
        "responses": args.responses,
        "panel_h5ad": args.panel_h5ad,
        "pair_metadata": args.pair_metadata,
        "prediction_model": "pair_model",
        "pair_model_fit": pair_model_details,
        "precision": args.precision,
        "cv": args.cv,
        "n_pairs": int(len(condition_ids)),
        "n_drugs": int(len(drugs)),
        "n_programs": int(len(program_names)),
        "additive_baseline": additive_summary,
        "interaction_model": interaction_summary,
        "interaction_residual_only": residual_summary,
    }
    (out_dir / "summary.json").write_text(json.dumps(clean_json(summary), indent=2) + "\n")
    return summary
