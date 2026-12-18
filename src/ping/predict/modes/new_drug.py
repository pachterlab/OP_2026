"""ping predict new drug mode(s)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ping import __version__
from ping.metrics import clean_json
from ..conditions import (
    aggregate_single_drug_responses,
    read_pair_metadata,
    read_response_variance,
    single_drug_variances,
)
from ..interactions import (
    build_observed_pair_responses,
    nearest_training_name,
)
from ..kernels import (
    descriptor_kernel,
    kernel_ridge_predict,
    kernel_ridge_single_lodo_gcv_full,
    parse_name_list,
    read_drug_descriptors,
)
from ..reporting import (
    metrics_frame,
    read_matrix,
    read_precision,
    summarize_metric_table,
    top_residual_programs,
    write_response_outputs,
)
from ..pair_model import PairModelFit, fit_pair_model
from ..ridge import parse_alphas


def _fit_pair_model_for_new_drugs(
    single_responses: pd.DataFrame,
    single_variance: dict[str, np.ndarray],
    variance: pd.DataFrame,
    train_pairs: pd.DataFrame,
    train_observed: np.ndarray,
    precision: np.ndarray,
) -> PairModelFit:
    """PING's pair model fit on the training pairs, with the training drugs' observed single responses; each
    training pair is one pair condition, with that condition's response variance."""
    singles = {str(d): single_responses.loc[d].to_numpy(dtype=float) for d in single_responses.index}
    records = train_pairs.to_dict("records")
    keep = [i for i, r in enumerate(records) if str(r["drug_a"]) in singles and str(r["drug_b"]) in singles]
    triples = [(str(records[i]["drug_a"]), str(records[i]["drug_b"]), train_observed[i]) for i in keep]
    pair_variance = [variance.loc[str(records[i]["source_condition_id"])].to_numpy(dtype=float) for i in keep]
    return fit_pair_model(singles, triples, single_variance={d: single_variance[d] for d in singles},
                          pair_variance=pair_variance, precision=precision)


def _pair_model_departure(fit: PairModelFit, new_single: np.ndarray, partner: str, partner_single: np.ndarray) -> np.ndarray:
    """Departure from the additive sum for (new drug, partner): the new drug enters with its predicted single effect
    and no correction (it is in no training pair); the partner keeps its fitted correction, if any."""
    additive = new_single + partner_single
    return (fit.c0 - 1.0) * additive + fit.corrections.get(partner, np.zeros_like(additive))


def run_new_drug_descriptor_lodo(
    args: argparse.Namespace,
    responses: pd.DataFrame,
    metadata: pd.DataFrame,
    descriptors: pd.DataFrame,
) -> dict:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    program_names = responses.columns.astype(str).tolist()
    precision = read_precision(args.precision, program_names)

    single_responses, single_details = aggregate_single_drug_responses(responses, metadata)
    variance = read_response_variance(args.response_variance, responses)
    single_variance = single_drug_variances(variance, single_details)
    common_drugs = sorted(drug for drug in single_responses.index.astype(str) if drug in descriptors.index)
    missing_descriptors = sorted(set(single_responses.index.astype(str)) - set(common_drugs))
    if len(common_drugs) < 4:
        raise ValueError("leave-one-drug-out descriptor prediction requires at least four drugs with descriptors")

    single_responses = single_responses.loc[common_drugs]
    single_details = single_details.loc[single_details["drug"].astype(str).isin(common_drugs)].copy()
    single_details.to_csv(out_dir / "single_drug_metadata.csv", index=False)
    single_responses.to_csv(out_dir / "single_drug_observed_response.csv")

    pair_table, pair_observed, pair_additive, pair_interaction = build_observed_pair_responses(
        responses,
        metadata,
        single_responses,
        descriptors,
    )

    condition_ids = []
    observed_rows = []
    predicted_rows = []
    metadata_rows = []
    pair_condition_ids = []
    pair_additive_rows = []
    pair_observed_interaction_rows = []
    pair_predicted_interaction_rows = []
    single_alpha_rows = []
    nearest_single_rows = []
    pair_model_rows = []
    alphas = parse_alphas(args.alphas)

    detail_by_drug = single_details.set_index("drug").to_dict(orient="index")
    descriptor_values = descriptors.loc[common_drugs].to_numpy(dtype=float)
    single_response_values = single_responses.loc[common_drugs].to_numpy(dtype=float)
    single_lodo_predictions = None
    center_choices: dict[str, list[dict]] = {"single": []}
    if args.single_lodo_mode == "gcv-full":
        center_details: dict = {}
        single_lodo_predictions, single_full_alphas = kernel_ridge_single_lodo_gcv_full(
            descriptor_values,
            single_response_values,
            args.kernel,
            alphas,
            args.response_center,
            center_details,
        )
        center_choices["single"].append({"fold": "gcv_full_analytic_lodo", **center_details})
        for program_idx, alpha in enumerate(single_full_alphas):
            single_alpha_rows.append(
                {
                    "fold": "gcv_full_analytic_lodo",
                    "program_idx": program_idx,
                    "program": program_names[program_idx],
                    "selected_alpha": float(alpha),
                }
            )

    for heldout_drug in common_drugs:
        train_drugs = [drug for drug in common_drugs if drug != heldout_drug]
        train_idx = np.array([common_drugs.index(drug) for drug in train_drugs], dtype=int)
        heldout_idx = np.array([common_drugs.index(heldout_drug)], dtype=int)

        if single_lodo_predictions is None:
            center_details = {}
            predicted_single, single_alphas, single_kernel_test = kernel_ridge_predict(
                descriptor_values[train_idx],
                single_response_values[train_idx],
                descriptor_values[heldout_idx],
                args.kernel,
                alphas,
                args.response_center,
                center_details,
            )
            center_choices["single"].append({"fold": heldout_drug, **center_details})
            for program_idx, alpha in enumerate(single_alphas):
                single_alpha_rows.append(
                    {
                        "fold": heldout_drug,
                        "program_idx": program_idx,
                        "program": program_names[program_idx],
                        "selected_alpha": float(alpha),
                    }
                )
        else:
            predicted_single = single_lodo_predictions[heldout_idx]
            single_kernel_test = descriptor_kernel(
                descriptor_values[heldout_idx],
                descriptor_values[train_idx],
                args.kernel,
            )
        nearest_single = nearest_training_name([heldout_drug], train_drugs, single_kernel_test).iloc[0]
        nearest_single_rows.append(
            {
                "heldout_drug": heldout_drug,
                "nearest_training_drug": nearest_single["nearest_training_item"],
                "nearest_training_similarity": nearest_single["nearest_training_similarity"],
            }
        )

        condition_id = f"holdout:{heldout_drug}__single"
        condition_ids.append(condition_id)
        observed_rows.append(single_response_values[heldout_idx[0]])
        predicted_rows.append(predicted_single[0])
        detail = detail_by_drug.get(heldout_drug, {})
        metadata_rows.append(
            {
                "condition_id": condition_id,
                "source_condition_id": str(detail.get("sample_ids", heldout_drug)),
                "prediction_role": "single",
                "heldout_drug": heldout_drug,
                "known_partner": "",
                "drug_a": heldout_drug,
                "drug_b": "",
                "category_a": str(detail.get("category", "")),
                "category_b": "",
                "category_pair": "",
                "combo_key": heldout_drug,
                "single_nearest_training_drug": nearest_single["nearest_training_item"],
                "single_nearest_training_similarity": nearest_single["nearest_training_similarity"],
            }
        )

        if pair_table.empty:
            continue
        pair_involves_heldout = (pair_table["drug_a"].astype(str) == heldout_drug) | (
            pair_table["drug_b"].astype(str) == heldout_drug
        )
        heldout_pair_idx = np.flatnonzero(pair_involves_heldout.to_numpy())
        if heldout_pair_idx.size == 0:
            continue
        train_pair_mask = ~pair_involves_heldout.to_numpy()
        train_pair_idx = np.flatnonzero(train_pair_mask)
        heldout_pairs = pair_table.iloc[heldout_pair_idx].copy()
        train_pairs = pair_table.iloc[train_pair_idx].copy()

        predicted_interaction = np.zeros((len(heldout_pairs), len(program_names)), dtype=float)
        fit = _fit_pair_model_for_new_drugs(single_responses.loc[train_drugs], single_variance, variance,
                                            train_pairs, pair_observed[train_pair_idx], precision)
        pair_model_rows.append({"fold": heldout_drug, **fit.hyperparameters(),
                                "n_training_pairs": int(len(train_pairs))})
        for local_idx, pair_row in enumerate(heldout_pairs.to_dict("records")):
            partner = str(pair_row["drug_b"]) if str(pair_row["drug_a"]) == heldout_drug else str(pair_row["drug_a"])
            if partner in single_responses.index:
                predicted_interaction[local_idx] = _pair_model_departure(
                    fit, predicted_single[0], partner, single_responses.loc[partner].to_numpy(dtype=float))

        for local_idx, (source_idx, pair_row) in enumerate(zip(heldout_pair_idx, heldout_pairs.to_dict("records"))):
            drug_a = str(pair_row["drug_a"])
            drug_b = str(pair_row["drug_b"])
            partner = drug_b if drug_a == heldout_drug else drug_a
            if partner not in single_responses.index:
                continue
            additive_prediction = predicted_single[0] + single_responses.loc[partner].to_numpy(dtype=float)
            predicted = additive_prediction + predicted_interaction[local_idx]
            pair_condition_id = f"holdout:{heldout_drug}__pair:{pair_row['source_condition_id']}"
            condition_ids.append(pair_condition_id)
            observed_rows.append(pair_observed[source_idx])
            predicted_rows.append(predicted)
            pair_condition_ids.append(pair_condition_id)
            pair_additive_rows.append(additive_prediction)
            pair_observed_interaction_rows.append(pair_interaction[source_idx])
            pair_predicted_interaction_rows.append(predicted_interaction[local_idx])
            metadata_rows.append(
                {
                    "condition_id": pair_condition_id,
                    "source_condition_id": str(pair_row["source_condition_id"]),
                    "prediction_role": "pair",
                    "heldout_drug": heldout_drug,
                    "known_partner": partner,
                    "drug_a": drug_a,
                    "drug_b": drug_b,
                    "category_a": str(pair_row["category_a"]),
                    "category_b": str(pair_row["category_b"]),
                    "category_pair": str(pair_row["category_pair"]),
                    "combo_key": str(pair_row["combo_key"]),
                    "single_nearest_training_drug": nearest_single["nearest_training_item"],
                    "single_nearest_training_similarity": nearest_single["nearest_training_similarity"],
                }
            )

    observed = np.vstack(observed_rows)
    predicted = np.vstack(predicted_rows)
    prediction_metadata = pd.DataFrame(metadata_rows)
    metrics = metrics_frame(condition_ids, observed, predicted, prediction_metadata)

    write_response_outputs(out_dir, condition_ids, program_names, observed, predicted)
    prediction_metadata.to_csv(out_dir / "prediction_conditions.csv", index=False)
    metrics.to_csv(out_dir / "prediction_metrics_by_condition.csv", index=False)
    top_residual_programs(condition_ids, program_names, observed, predicted, args.top_n).to_csv(
        out_dir / "top_prediction_residual_programs.csv",
        index=False,
    )
    pd.DataFrame(single_alpha_rows).to_csv(out_dir / "selected_alphas_single_by_fold.csv", index=False)
    pd.DataFrame(nearest_single_rows).to_csv(out_dir / "nearest_training_drugs_by_fold.csv", index=False)
    if pair_model_rows:
        pd.DataFrame(pair_model_rows).to_csv(out_dir / "pair_model_by_fold.csv", index=False)
    if pair_condition_ids:
        pd.DataFrame(pair_additive_rows, index=pair_condition_ids, columns=program_names).to_csv(
            out_dir / "additive_predicted_response.csv"
        )
        pd.DataFrame(pair_observed_interaction_rows, index=pair_condition_ids, columns=program_names).to_csv(
            out_dir / "observed_interaction_residual.csv"
        )
        pd.DataFrame(pair_predicted_interaction_rows, index=pair_condition_ids, columns=program_names).to_csv(
            out_dir / "predicted_interaction_residual.csv"
        )

    descriptor_summary = pd.DataFrame(
        {
            "drug": common_drugs,
            "descriptor_norm": np.linalg.norm(descriptors.loc[common_drugs].to_numpy(dtype=float), axis=1),
            "has_single_response": True,
        }
    )
    descriptor_summary.to_csv(out_dir / "drug_descriptor_summary.csv", index=False)
    center_rows = [{"model": model, **row} for model, rows in center_choices.items() for row in rows]
    pd.DataFrame(center_rows).to_csv(out_dir / "response_center_choices.csv", index=False)

    summary_rows = []
    summary = {
        "method": args.method_label,
        "responses": args.responses,
        "descriptors": args.descriptors,
        "panel_h5ad": args.panel_h5ad,
        "pair_metadata": args.pair_metadata,
        "prediction_model": "descriptor_kernel_ridge_new_drug_response",
        "version": f"PING {__version__}",
        "cv": args.cv,
        "kernel": args.kernel,
        "response_variance": args.response_variance,
        "precision": args.precision,
        "single_lodo_mode": args.single_lodo_mode,
        "response_center": args.response_center,
        "response_center_chosen_counts": {
            model: pd.Series([r["response_center_chosen"] for r in rows]).value_counts().to_dict()
            for model, rows in center_choices.items() if rows
        },
        "alpha_selection": "generalized_cross_validation",
        "alpha_per_target": True,
        "n_drugs_with_single_responses": int(len(common_drugs)),
        "n_missing_descriptor_drugs": int(len(missing_descriptors)),
        "missing_descriptor_drugs": missing_descriptors,
        "n_pair_samples": int(len(pair_table)),
        "n_predictions": int(len(condition_ids)),
        "n_programs": int(len(program_names)),
        "by_prediction_role": {},
    }
    overall = summarize_metric_table(metrics, observed, predicted)
    summary["overall"] = overall
    summary_rows.append({"group": "overall", **overall})
    for role, group in metrics.groupby("prediction_role", observed=False):
        idx = group.index.to_numpy()
        role_summary = summarize_metric_table(group, observed[idx], predicted[idx])
        summary["by_prediction_role"][str(role)] = role_summary
        summary_rows.append({"group": str(role), **role_summary})
    pd.DataFrame(summary_rows).to_csv(out_dir / "prediction_metrics_summary.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(clean_json(summary), indent=2) + "\n")
    return summary


def run_new_drug_descriptor_fit_all(
    args: argparse.Namespace,
    responses: pd.DataFrame,
    metadata: pd.DataFrame,
    descriptors: pd.DataFrame,
) -> dict:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    program_names = responses.columns.astype(str).tolist()
    precision = read_precision(args.precision, program_names)
    single_responses, single_details = aggregate_single_drug_responses(responses, metadata)
    variance = read_response_variance(args.response_variance, responses)
    single_variance = single_drug_variances(variance, single_details)
    observed_drugs = sorted(drug for drug in single_responses.index.astype(str) if drug in descriptors.index)
    if len(observed_drugs) < 3:
        raise ValueError("fit-all descriptor prediction requires at least three observed drugs with descriptors")

    requested = parse_name_list(args.predict_drugs)
    if requested:
        predict_drugs = requested
    else:
        predict_drugs = sorted(set(descriptors.index.astype(str)) - set(observed_drugs))
    missing = sorted(set(predict_drugs) - set(descriptors.index.astype(str)))
    if missing:
        raise ValueError(f"Prediction drugs are missing descriptor rows: {missing}")
    if not predict_drugs:
        raise ValueError("No prospective drugs to predict; provide --predict-drugs or extra descriptor rows")

    alphas = parse_alphas(args.alphas)
    x_train = descriptors.loc[observed_drugs].to_numpy(dtype=float)
    y_train = single_responses.loc[observed_drugs].to_numpy(dtype=float)
    x_predict = descriptors.loc[predict_drugs].to_numpy(dtype=float)
    single_center_details: dict = {}
    predicted_singles, single_alphas, single_kernel_test = kernel_ridge_predict(
        x_train,
        y_train,
        x_predict,
        args.kernel,
        alphas,
        args.response_center,
        single_center_details,
    )
    nearest_single = nearest_training_name(predict_drugs, observed_drugs, single_kernel_test)

    train_pair_table, train_pair_observed, _, _ = build_observed_pair_responses(
        responses,
        metadata,
        single_responses.loc[observed_drugs],
        descriptors,
    )

    if args.predict_pairs_with == "none":
        partner_drugs = []
    elif args.predict_pairs_with == "all":
        partner_drugs = observed_drugs
    else:
        partner_drugs = parse_name_list(args.predict_pairs_with)
        unknown_partners = sorted(set(partner_drugs) - set(observed_drugs))
        if unknown_partners:
            raise ValueError(f"Pair partner drugs are not observed single drugs: {unknown_partners}")

    pair_model_fit = None
    pair_model_details = None
    if partner_drugs:
        pair_model_fit = _fit_pair_model_for_new_drugs(single_responses.loc[observed_drugs], single_variance,
                                                       variance, train_pair_table, train_pair_observed, precision)
        pair_model_details = {**pair_model_fit.hyperparameters(), "n_training_pairs": int(len(train_pair_table))}

    condition_ids = []
    prediction_rows = []
    metadata_rows = []
    pair_condition_ids = []
    pair_additive_rows = []
    pair_predicted_interaction_rows = []

    single_pred_by_drug = {drug: predicted_singles[idx] for idx, drug in enumerate(predict_drugs)}
    nearest_by_drug = nearest_single.set_index("query").to_dict(orient="index")
    for drug in predict_drugs:
        condition_id = f"prospective:{drug}__single"
        condition_ids.append(condition_id)
        prediction_rows.append(single_pred_by_drug[drug])
        near = nearest_by_drug[drug]
        metadata_rows.append(
            {
                "condition_id": condition_id,
                "prediction_role": "single",
                "predicted_drug": drug,
                "known_partner": "",
                "drug_a": drug,
                "drug_b": "",
                "single_nearest_training_drug": near["nearest_training_item"],
                "single_nearest_training_similarity": near["nearest_training_similarity"],
            }
        )

        for partner in partner_drugs:
            additive_prediction = single_pred_by_drug[drug] + single_responses.loc[partner].to_numpy(dtype=float)
            predicted_interaction = _pair_model_departure(
                pair_model_fit, single_pred_by_drug[drug], partner, single_responses.loc[partner].to_numpy(dtype=float))
            condition_id = f"prospective:{drug}__pair:{partner}"
            condition_ids.append(condition_id)
            prediction = additive_prediction + predicted_interaction
            prediction_rows.append(prediction)
            pair_condition_ids.append(condition_id)
            pair_additive_rows.append(additive_prediction)
            pair_predicted_interaction_rows.append(predicted_interaction)
            near = nearest_by_drug[drug]
            metadata_rows.append(
                {
                    "condition_id": condition_id,
                    "prediction_role": "pair",
                    "predicted_drug": drug,
                    "known_partner": partner,
                    "drug_a": drug,
                    "drug_b": partner,
                    "single_nearest_training_drug": near["nearest_training_item"],
                    "single_nearest_training_similarity": near["nearest_training_similarity"],
                }
            )

    predicted = np.vstack(prediction_rows)
    prediction_metadata = pd.DataFrame(metadata_rows)
    prediction_metadata.to_csv(out_dir / "prediction_conditions.csv", index=False)
    pd.DataFrame(predicted, index=condition_ids, columns=program_names).to_csv(out_dir / "predicted_response.csv")
    pd.DataFrame({"program": program_names, "selected_alpha": single_alphas}).to_csv(
        out_dir / "selected_alphas_single_fit_all.csv",
        index=False,
    )
    single_details.loc[single_details["drug"].astype(str).isin(observed_drugs)].to_csv(
        out_dir / "single_drug_metadata.csv",
        index=False,
    )
    single_responses.loc[observed_drugs].to_csv(out_dir / "single_drug_observed_response.csv")
    pd.DataFrame(predicted_singles, index=predict_drugs, columns=program_names).to_csv(
        out_dir / "single_drug_predicted_response.csv"
    )
    if pair_condition_ids:
        pd.DataFrame(pair_additive_rows, index=pair_condition_ids, columns=program_names).to_csv(
            out_dir / "additive_predicted_response.csv"
        )
        pd.DataFrame(pair_predicted_interaction_rows, index=pair_condition_ids, columns=program_names).to_csv(
            out_dir / "predicted_interaction_residual.csv"
        )

    summary = {
        "method": args.method_label,
        "responses": args.responses,
        "descriptors": args.descriptors,
        "panel_h5ad": args.panel_h5ad,
        "pair_metadata": args.pair_metadata,
        "prediction_model": "descriptor_kernel_ridge_prospective_new_drug_response",
        "version": f"PING {__version__}",
        "cv": args.cv,
        "kernel": args.kernel,
        "pair_model_fit": pair_model_details,
        "precision": args.precision,
        "response_center": args.response_center,
        "response_center_single": single_center_details,
        "alpha_selection": "generalized_cross_validation",
        "alpha_per_target": True,
        "n_observed_training_drugs": int(len(observed_drugs)),
        "n_prospective_drugs": int(len(predict_drugs)),
        "n_partner_drugs": int(len(partner_drugs)),
        "n_predictions": int(len(condition_ids)),
        "n_programs": int(len(program_names)),
    }
    (out_dir / "summary.json").write_text(json.dumps(clean_json(summary), indent=2) + "\n")
    return summary


def run_new_drug_descriptor(args: argparse.Namespace) -> dict:
    responses = read_matrix(args.responses)
    metadata = read_pair_metadata(args.panel_h5ad, args.pair_metadata)
    descriptors = read_drug_descriptors(args.descriptors)
    if args.cv == "leave-one-drug-out":
        return run_new_drug_descriptor_lodo(args, responses, metadata, descriptors)
    if args.cv == "fit-all":
        return run_new_drug_descriptor_fit_all(args, responses, metadata, descriptors)
    raise ValueError(f"Unknown descriptor new-drug CV mode: {args.cv}")
