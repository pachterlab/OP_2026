"""Top-level orchestration for the ping fit command."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .args import (
    parse_args,
    split_csv,
)
from .programs import read_table
from .network import (
    batch_control_rows,
    control_relative_rows,
    estimate_precision,
    normal_normal_eb_relative_effects,
    partial_correlation,
    symmetric_psd_square_root,
)
from .interpretation import write_matrix


def majority_batch(values) -> str:
    """Batch label assigned to a condition for matched-control lookup: the
    batch containing the largest number of its cells (ties -> smallest
    label)."""
    labels, counts = np.unique(np.asarray(values, dtype=str), return_counts=True)
    return str(labels[int(np.argmax(counts))])


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data, program_cols, preprocessing = read_table(input_path, args, output_dir)
    initial_cells = len(data)
    required_cols = [args.condition_col, *program_cols]
    if args.batch_col is not None:
        required_cols.append(args.batch_col)
    data = data.dropna(subset=required_cols).copy()
    data[args.condition_col] = data[args.condition_col].astype(str)
    if args.batch_col is not None:
        data[args.batch_col] = data[args.batch_col].astype(str)

    counts = data[args.condition_col].value_counts(sort=False)
    keep_conditions = counts[counts >= args.min_cells].index
    data = data[data[args.condition_col].isin(keep_conditions)].copy()
    if data.empty:
        raise ValueError("no cells remain after missing-value and min-cell filtering")

    x_raw = data[program_cols].to_numpy(dtype=float)
    global_mean = x_raw.mean(axis=0)
    global_std = x_raw.std(axis=0, ddof=0)
    finite_variable = np.isfinite(global_std) & (global_std > 0)
    dropped_constant = [col for col, keep in zip(program_cols, finite_variable) if not keep]
    if dropped_constant and not args.drop_constant:
        raise ValueError(f"constant or non-finite program columns found: {dropped_constant}")
    program_cols = [col for col, keep in zip(program_cols, finite_variable) if keep]
    x_raw = x_raw[:, finite_variable]
    global_mean = global_mean[finite_variable]
    global_std = global_std[finite_variable]
    if not program_cols:
        raise ValueError("all program columns were constant or non-finite")

    if args.standardize == "global":
        x = (x_raw - global_mean) / global_std
    else:
        x = x_raw
        global_mean = np.zeros(x.shape[1])
        global_std = np.ones(x.shape[1])

    condition = data[args.condition_col].to_numpy()
    condition_order = list(pd.unique(condition))
    condition_to_index = {name: idx for idx, name in enumerate(condition_order)}
    condition_index = np.array([condition_to_index[name] for name in condition], dtype=int)
    condition_batch = None
    multi_batch_conditions: list[str] = []
    if args.batch_col is not None:
        batch_by_condition = data.groupby(args.condition_col, observed=False)[args.batch_col].agg(
            majority_batch
        )
        n_batches_by_condition = data.groupby(args.condition_col, observed=False)[args.batch_col].nunique()
        multi_batch_conditions = n_batches_by_condition[n_batches_by_condition > 1].index.astype(str).tolist()
        condition_batch = np.array([batch_by_condition.loc[name] for name in condition_order], dtype=object)

    means = np.vstack([x[condition_index == idx].mean(axis=0) for idx in range(len(condition_order))])
    fitted_means = means[condition_index]
    residuals = x - fitted_means

    control_labels = split_csv(args.control_labels)
    if args.control_regex:
        control_pattern = re.compile(args.control_regex)
        control_labels.extend([label for label in condition_order if control_pattern.search(label)])
        control_labels = list(dict.fromkeys(control_labels))
    controls_present = [label for label in control_labels if label in condition_to_index]
    controls_missing = [label for label in control_labels if label not in condition_to_index]
    control_rows = [condition_to_index[label] for label in controls_present]

    # Control reference of each batch, from the controls' own cells in that batch.
    reference_means, control_reference, rows_by_batch = means, None, None
    if control_rows and args.batch_col is not None:
        control_reference = batch_control_rows(
            x, condition_index, data[args.batch_col].to_numpy(), control_rows, means)
        reference_means, _, rows_by_batch = control_reference

    relative_means = None
    relative_mode = None
    if control_rows:
        relative_means, relative_mode = control_relative_rows(
            reference_means, control_rows, condition_batch, rows_by_batch)

    if args.network_data == "cell-residuals":
        network_samples = residuals
    elif args.network_data == "cell-total":
        network_samples = x
    elif args.network_data == "condition-means":
        network_samples = means
    else:
        if relative_means is None:
            network_samples = means
        else:
            control_row_set = set(control_rows)
            non_control_rows = [
                idx for idx in range(len(condition_order)) if idx not in control_row_set
            ]
            network_samples = (
                relative_means[non_control_rows]
                if len(non_control_rows) >= 2
                else relative_means
            )

    covariance, precision, covariance_details = estimate_precision(
        network_samples,
        args.shrinkage,
        args.ridge,
        args.glasso_cv_folds,
    )
    covariance_details["network_data"] = args.network_data
    covariance_details["n_network_rows"] = int(network_samples.shape[0])
    network = partial_correlation(precision)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        h = means @ precision
    if not np.all(np.isfinite(h)):
        raise FloatingPointError("non-finite canonical condition vectors")

    n_cells_by_condition = [int(np.sum(condition_index == idx)) for idx in range(len(condition_order))]
    condition_summary = pd.DataFrame(
        {
            "condition": condition_order,
            "n_cells": n_cells_by_condition,
        }
    )
    if condition_batch is not None:
        condition_summary["batch"] = condition_batch
    condition_summary.to_csv(output_dir / "condition_summary.csv", index=False)
    write_matrix(output_dir / "condition_means.csv", means, condition_order, program_cols)
    write_matrix(output_dir / "precision.csv", precision, program_cols, program_cols)
    write_matrix(output_dir / "J_partial_correlation.csv", network, program_cols, program_cols)
    write_matrix(output_dir / "natural_parameter_means.csv", h, condition_order, program_cols)

    effect_shrinkage_details = None
    if controls_present:
        reference_h = h if reference_means is means else reference_means @ precision
        relative_h, relative_mode = control_relative_rows(reference_h, control_rows, condition_batch, rows_by_batch)
        write_matrix(output_dir / "natural_parameter_response.csv", relative_h, condition_order, program_cols)
        precision_sqrt = symmetric_psd_square_root(precision)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            standardized_relative_means = relative_means @ precision_sqrt
        if not np.all(np.isfinite(standardized_relative_means)):
            raise FloatingPointError("non-finite standardized relative mean responses")
        write_matrix(output_dir / "control_relative_response.csv", relative_means, condition_order, program_cols)
        write_matrix(
            output_dir / "whitened_relative_response.csv",
            standardized_relative_means,
            condition_order,
            program_cols,
        )
        eb_relative_means, eb_weights, eb_posterior_var, sampling_var, effect_shrinkage_details = normal_normal_eb_relative_effects(
            x,
            means,
            relative_means,
            condition_index,
            control_rows,
            condition_batch,
            control_reference,
        )
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            eb_standardized = eb_relative_means @ precision_sqrt
        if not np.all(np.isfinite(eb_standardized)):
            raise FloatingPointError("non-finite standardized empirical-Bayes mean responses")
        write_matrix(
            output_dir / "control_relative_response_eb.csv",
            eb_relative_means,
            condition_order,
            program_cols,
        )
        write_matrix(
            output_dir / "whitened_relative_response_eb.csv",
            eb_standardized,
            condition_order,
            program_cols,
        )
        write_matrix(
            output_dir / "effect_shrinkage_weights.csv",
            eb_weights,
            condition_order,
            program_cols,
        )
        # Per-program variance of each response file's rows, for the pair model's measurement noise: the raw
        # response's sampling variance and the shrunk response's posterior variance.
        write_matrix(
            output_dir / "control_relative_response_variance.csv",
            sampling_var,
            condition_order,
            program_cols,
        )
        write_matrix(
            output_dir / "control_relative_response_eb_variance.csv",
            eb_posterior_var,
            condition_order,
            program_cols,
        )

    scaling = pd.DataFrame(
        {
            "program": program_cols,
            "global_mean": global_mean,
            "global_scale": global_std,
        }
    )
    scaling.to_csv(output_dir / "feature_scaling.csv", index=False)

    metadata = {
        "model": "ping (pooled Gaussian graphical model)",
        "input": str(input_path),
        "condition_column": args.condition_col,
        "batch_column": args.batch_col,
        "n_cells_initial": int(initial_cells),
        "n_cells_used": int(len(data)),
        "n_conditions": int(len(condition_order)),
        "n_programs": int(len(program_cols)),
        "standardize": args.standardize,
        "preprocessing": preprocessing,
        "dropped_constant_programs": dropped_constant,
        "covariance": covariance_details,
        "outputs": {
            "J_partial_correlation.csv": "shared program-program partial-correlation network",
            "precision.csv": "shared Gaussian precision matrix Omega",
            "natural_parameter_means.csv": "condition-specific canonical vectors r_c = Omega mu_c",
            "condition_means.csv": "condition mean program scores on the fitted scale",
            "condition_summary.csv": "cell counts per retained condition",
            "feature_scaling.csv": "global mean and scale applied to each program",
        },
        "control_labels_requested": control_labels,
        "control_labels_used": controls_present,
        "control_labels_missing": controls_missing,
    }
    if args.batch_col is not None:
        metadata["multi_batch_conditions"] = multi_batch_conditions
        if control_reference is not None:
            # control conditions spanning batches enter each batch's reference through their cells in that batch
            metadata["n_control_rows_split_by_batch"] = int(reference_means.shape[0] - means.shape[0])
    if controls_present:
        metadata["relative_response_mode"] = relative_mode
        metadata["outputs"][
            "natural_parameter_response.csv"
        ] = "canonical natural-parameter response r_c minus matched controls"
        metadata["outputs"][
            "control_relative_response.csv"
        ] = "mean-coordinate response mu_c minus matched controls"
        metadata["outputs"][
            "whitened_relative_response.csv"
        ] = "Mahalanobis-standardized mean response (mu_c minus controls) Omega^{1/2}"
        metadata["outputs"][
            "control_relative_response_eb.csv"
        ] = "normal-normal empirical-Bayes shrunk mean-coordinate response"
        metadata["outputs"][
            "whitened_relative_response_eb.csv"
        ] = "Mahalanobis-standardized empirical-Bayes shrunk mean response"
        metadata["outputs"][
            "effect_shrinkage_weights.csv"
        ] = "condition- and program-specific normal-normal empirical-Bayes shrinkage weights"
        metadata["effect_shrinkage"] = effect_shrinkage_details
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
