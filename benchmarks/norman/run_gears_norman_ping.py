#!/usr/bin/env python3
"""Run a PING genetic-perturbation benchmark on the GEARS Norman split."""

from __future__ import annotations

__import__("sys").path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "scripts"))

import argparse
import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc


from ping.fit import cell_residual_precision, normalize_matrix, partial_correlation as precision_to_parcor
from ping.metrics import clean_json
from gears.data_utils import DataSplitter
from ping.predict import (
    build_gene_kernel_from_go,
    build_genetic_design,
    condition_summaries,
    expected_matched_responses,
    fit_pair_model,
    fit_entity_kernel_ridge_extrapolation,
    metrics_frame,
    summarize_metric_table,
    top_residual_programs,
)
from ping.predict.ridge import DEFAULT_ALPHAS, parse_alphas
from ping.shrinkage import normal_normal_shrinkage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "helpers"))
from gears_style_metrics import de_indices_by_condition, gears_condition_metrics, summarize_gears_metrics  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare condition-level PING responses for GEARS Norman and "
            "evaluate kernel-ridge perturbation predictors on the official "
            "simulation split."
        )
    )
    parser.add_argument(
        "--adata",
        default="data/geo_norman_gears/norman/perturb_processed.h5ad",
        help="GEARS/Norman processed AnnData file.",
    )
    parser.add_argument(
        "--go",
        default="data/geo_norman_gears/norman/go.csv",
        help="GEARS GO similarity edge list.",
    )
    parser.add_argument("--output-dir", default="norman_gears_ping_gene_kernel_prediction")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--batch-col", default="gemgroup",
                        help="obs column of the batch (10x lane) whose control cells each condition is compared with.")
    parser.add_argument("--cell-type-col", default="cell_type")
    parser.add_argument("--train-gene-set-size", type=float, default=0.75)
    parser.add_argument("--combo-seen2-train-frac", type=float, default=0.75)
    parser.add_argument(
        "--split-conditions-csv",
        default=None,
        help=(
            "Optional GEARS split table with split, condition, and n_perturbed_genes columns. "
            "When supplied, PING is trained/evaluated on exactly these conditions instead of "
            "rerunning DataSplitter."
        ),
    )
    parser.add_argument(
        "--split-subgroup-pkl",
        default=None,
        help="Optional GEARS subgroup pickle saved from PertData.subgroup for exact subgroup labels.",
    )
    parser.add_argument(
        "--alphas",
        default=DEFAULT_ALPHAS,
        help="Comma-separated penalties for the stage-1 GO-kernel ridge extrapolation of single effects (GCV).",
    )
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument(
        "--normalization",
        choices=("none", "logcp10k", "pflog"),
        default="none",
        help=(
            "Expression normalization. 'none' trusts adata.X as already the correct "
            "representation with no further transform (default -- use this when "
            "--adata points at a derived program-score h5ad, e.g. the program-space "
            "PING fit reading prepare_norman_program_scores.py's output; adata.X there "
            "is NMF program scores, which must not be re-normalized). 'logcp10k' "
            "applies log1p(CP10K) on raw counts from layers['counts'] -- use this for "
            "gene-space fits reading a raw-count h5ad directly (the log1p-everywhere "
            "convention now used project-wide; NOT the same as trusting adata.X, which "
            "for a raw-count h5ad like geo_norman_gears is genuinely unnormalized). "
            "'pflog' applies PFlog (shifted-CLR) via scclr on raw counts from "
            "layers['counts'] -- retained for backward comparison only."
        ),
    )
    return parser.parse_args()


def condition_genes(condition: str) -> tuple[str, ...]:
    if condition == "ctrl":
        return ()
    genes = tuple(g for g in condition.split("+") if g != "ctrl")
    if len(genes) not in (1, 2):
        raise ValueError(f"Unexpected Norman condition label: {condition}")
    return genes


def add_gears_split(
    adata,
    condition_summary: pd.DataFrame,
    seed: int,
    train_gene_set_size: float,
    combo_seen2_train_frac: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    splitter = DataSplitter(adata, split_type="simulation")
    split_adata, subgroup = splitter.split_data(
        train_gene_set_size=train_gene_set_size,
        combo_seen2_train_frac=combo_seen2_train_frac,
        seed=seed,
    )
    split_map = (
        split_adata.obs[["condition", "split"]]
        .drop_duplicates()
        .assign(condition=lambda x: x["condition"].astype(str), split=lambda x: x["split"].astype(str))
        .set_index("condition")["split"]
        .to_dict()
    )
    subgroup_map: dict[str, str] = {}
    for name, conditions in subgroup["test_subgroup"].items():
        for condition in conditions:
            subgroup_map[str(condition)] = name
    for name, conditions in subgroup["val_subgroup"].items():
        for condition in conditions:
            subgroup_map[str(condition)] = "val_" + name

    out = condition_summary.copy()
    out["split"] = out["condition"].map(split_map).fillna("unassigned")
    out["gears_subgroup"] = out["condition"].map(subgroup_map).fillna("")
    subgroup_rows = []
    for key in ("test_subgroup", "val_subgroup"):
        for subgroup_name, conditions in subgroup[key].items():
            for condition in conditions:
                subgroup_rows.append(
                    {
                        "split_family": key.replace("_subgroup", ""),
                        "subgroup": subgroup_name,
                        "condition": str(condition),
                    }
                )
    return out, pd.DataFrame(subgroup_rows)


def add_existing_gears_split(
    condition_summary: pd.DataFrame,
    split_conditions_csv: str | Path,
    split_subgroup_pkl: str | Path | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_table = pd.read_csv(split_conditions_csv)
    required = {"split", "condition", "n_perturbed_genes"}
    missing = required - set(split_table.columns)
    if missing:
        raise ValueError(f"Split table is missing columns: {sorted(missing)}")
    split_table = split_table.assign(
        condition=lambda x: x["condition"].astype(str),
        split=lambda x: x["split"].astype(str),
    )
    duplicate_conditions = split_table.loc[split_table["condition"].duplicated(), "condition"].tolist()
    if duplicate_conditions:
        raise ValueError(f"Split table contains duplicate conditions: {duplicate_conditions[:5]}")

    split_map = split_table.set_index("condition")["split"].to_dict()
    expected_conditions = set(split_map)
    observed_conditions = set(condition_summary["condition"].astype(str))
    missing_from_adata = sorted(expected_conditions - observed_conditions)
    if missing_from_adata:
        raise ValueError(f"Split table conditions are absent from AnnData: {missing_from_adata[:5]}")

    subgroup_rows = []
    subgroup_map: dict[str, str] = {}
    if split_subgroup_pkl is not None:
        with open(split_subgroup_pkl, "rb") as handle:
            subgroup = pickle.load(handle)
        for key in ("test_subgroup", "val_subgroup"):
            for subgroup_name, conditions in subgroup.get(key, {}).items():
                split_family = key.replace("_subgroup", "")
                label = str(subgroup_name) if split_family == "test" else "val_" + str(subgroup_name)
                for condition in conditions:
                    condition = str(condition)
                    if condition not in expected_conditions:
                        continue
                    subgroup_map[condition] = label
                    subgroup_rows.append(
                        {
                            "split_family": split_family,
                            "subgroup": str(subgroup_name),
                            "condition": condition,
                        }
                    )

    out = condition_summary.loc[condition_summary["condition"].astype(str).isin(expected_conditions)].copy()
    out["split"] = out["condition"].map(split_map).fillna("unassigned")
    out["gears_subgroup"] = out["condition"].map(subgroup_map).fillna("")
    return out.reset_index(drop=True), pd.DataFrame(subgroup_rows)


def summarize_metrics(metrics: pd.DataFrame, observed: np.ndarray, predicted: np.ndarray) -> dict[str, float | int]:
    summary = summarize_metric_table(metrics, observed, predicted)
    cosine = metrics["cosine_observed_predicted"]
    summary["n_undefined_cosine"] = int(cosine.isna().sum())
    summary["mean_cosine_zero_undefined"] = float(cosine.fillna(0.0).mean())
    summary["median_cosine_zero_undefined"] = float(cosine.fillna(0.0).median())
    return summary


def _score_and_write(
    model: str,
    target_name: str,
    condition_ids: list[str],
    meta: pd.DataFrame,
    observed: np.ndarray,
    predicted: np.ndarray,
    condition_means_rows: np.ndarray,
    control_mean: np.ndarray,
    de_index_by_condition: dict[str, dict[str, list[int]]],
    gene_names: list[str],
    out_dir: Path,
    top_n: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Per-condition metrics, per-stratum summaries, GEARS-style expression metrics and response CSVs for one model."""
    meta = meta.reset_index(drop=True)
    predicted_expression = predicted + control_mean.reshape(1, -1)
    metrics = metrics_frame(condition_ids, observed, predicted, meta)
    metrics.insert(0, "target", target_name)
    metrics.insert(0, "model", model)

    split = meta["split"].to_numpy()
    n_genes = meta["n_perturbed_genes"].to_numpy()
    rows = []
    for label, mask in {
        "all_eval": np.ones(len(condition_ids), dtype=bool),
        "test": split == "test",
        "val": split == "val",
        "test_single": (split == "test") & (n_genes == 1),
        "test_pair": (split == "test") & (n_genes == 2),
    }.items():
        if np.any(mask):
            rows.append({"model": model, "target": target_name, "stratum": label,
                         **summarize_metrics(metrics.loc[mask], observed[mask], predicted[mask])})
    for subgroup, group in meta.groupby("gears_subgroup", observed=False):
        if subgroup and not subgroup.startswith("val_"):
            idx = group.index.to_numpy()
            rows.append({"model": model, "target": target_name, "stratum": subgroup,
                         **summarize_metrics(metrics.iloc[idx], observed[idx], predicted[idx])})
    summary = pd.DataFrame(rows)

    safe = f"{target_name}_{model}"
    pd.DataFrame(observed, index=condition_ids, columns=gene_names).to_csv(out_dir / f"observed_response_{safe}.csv")
    pd.DataFrame(predicted, index=condition_ids, columns=gene_names).to_csv(out_dir / f"predicted_response_{safe}.csv")
    pd.DataFrame(observed - predicted, index=condition_ids, columns=gene_names).to_csv(
        out_dir / f"prediction_residual_response_{safe}.csv"
    )
    pd.DataFrame(condition_means_rows, index=condition_ids, columns=gene_names).to_csv(
        out_dir / f"observed_mean_expression_{safe}.csv"
    )
    pd.DataFrame(predicted_expression, index=condition_ids, columns=gene_names).to_csv(
        out_dir / f"predicted_mean_expression_{safe}.csv"
    )
    gears_metrics = pd.DataFrame([
        gears_condition_metrics(
            model=model,
            target=target_name,
            condition=condition,
            split=str(meta.iloc[i]["split"]),
            subgroup=str(meta.iloc[i]["gears_subgroup"]),
            n_perturbed_genes=int(meta.iloc[i]["n_perturbed_genes"]),
            predicted_mean=predicted_expression[i],
            observed_mean=condition_means_rows[i],
            control_mean=control_mean,
            de_indices=de_index_by_condition.get(condition, {}),
        )
        for i, condition in enumerate(condition_ids)
    ])
    top_residual_programs(condition_ids, gene_names, observed, predicted, top_n).to_csv(
        out_dir / f"top_prediction_residual_genes_{safe}.csv",
        index=False,
    )
    return metrics, summary, gears_metrics


def _train_singles_and_pairs(
    condition_summary: pd.DataFrame, y: np.ndarray, y_pair: np.ndarray, var: np.ndarray, var_pair: np.ndarray
) -> tuple[dict[str, np.ndarray], list[tuple[str, str, np.ndarray]], dict[str, np.ndarray], list[np.ndarray]]:
    """Train-split single effects (from `y`, with variances `var`) and the train-split doubles whose two genes
    both have one (responses from `y_pair`, variances `var_pair`) -- the training data of PING's pair model."""
    split = condition_summary["split"].to_numpy()
    n_genes = condition_summary["n_perturbed_genes"].to_numpy()
    single_rows = np.flatnonzero((split == "train") & (n_genes == 1))
    singles = {condition_summary.iloc[i]["gene_a"]: y[i] for i in single_rows}
    single_variance = {condition_summary.iloc[i]["gene_a"]: var[i] for i in single_rows}
    pair_rows = [i for i in np.flatnonzero((split == "train") & (n_genes == 2))
                 if condition_summary.iloc[i]["gene_a"] in singles and condition_summary.iloc[i]["gene_b"] in singles]
    triples = [(condition_summary.iloc[i]["gene_a"], condition_summary.iloc[i]["gene_b"], y_pair[i])
               for i in pair_rows]
    return singles, triples, single_variance, [var_pair[i] for i in pair_rows]


def run_pair_model(
    target_name: str,
    y: np.ndarray,
    y_eval: np.ndarray,
    condition_summary: pd.DataFrame,
    condition_means: np.ndarray,
    control_mean: np.ndarray,
    de_index_by_condition: dict[str, dict[str, list[int]]],
    gene_names: list[str],
    out_dir: Path,
    top_n: int,
    var: np.ndarray,
    var_pair: np.ndarray,
    precision: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """PING's pair model shared with drug pairs (ping.predict.fit_pair_model: shared retention c0 + per-gene
    corrections, each pair's noise its measurement variance -- `var_pair` of the double, `var` of the two singles --
    plus an estimated unexplained variance, hyperparameters by exact leave-one-pair-out error)
    on held-out pairs whose two genes both have a train-split single (GEARS combo_seen2, the genetic analogue of drug
    LOCO). Single effects are the train-split singles of `y` (EB); training pairs are the train-split doubles with
    their raw responses (`y_eval`, as drug LOCO trains on unshrunk pair responses), which are also the scoring truth.
    Model name "pair_model"; the fit's c0 and per-gene corrections are written to pair_model_fit_<target>.json /
    pair_model_corrections_<target>.csv."""
    model = "pair_model"
    singles, triples, single_variance, pair_variance = _train_singles_and_pairs(condition_summary, y, y_eval, var,
                                                                                var_pair)
    eval_mask = (condition_summary["n_perturbed_genes"].to_numpy() == 2) & condition_summary["split"].isin(
        ["val", "test"]).to_numpy()
    eval_rows = [
        i for i in np.flatnonzero(eval_mask)
        if condition_summary.iloc[i]["gene_a"] in singles and condition_summary.iloc[i]["gene_b"] in singles
    ]
    empty_cols = ["model", "target", "condition"]
    if not triples or not eval_rows:
        return pd.DataFrame(columns=empty_cols), pd.DataFrame(columns=empty_cols), pd.DataFrame(columns=empty_cols)

    fit = fit_pair_model(singles, triples, single_variance=single_variance, pair_variance=pair_variance,
                         precision=precision)
    meta = condition_summary.iloc[eval_rows].reset_index(drop=True).copy()
    meta["condition_id"] = meta["condition"].astype(str)
    predicted = fit.predict(list(zip(meta["gene_a"], meta["gene_b"])))
    (out_dir / f"pair_model_fit_{target_name}.json").write_text(json.dumps(clean_json({
        **fit.hyperparameters(), "n_training_pairs": len(triples), "n_training_singles": len(singles)}),
        indent=2) + "\n")
    pd.DataFrame(fit.corrections, index=gene_names).T.sort_index().to_csv(
        out_dir / f"pair_model_corrections_{target_name}.csv")
    print(f"  [{model}] {target_name}: n_train_single={len(singles)}, n_train_pairs={len(triples)}, "
          f"n_eval_scored={len(eval_rows)}")
    return _score_and_write(model, target_name, meta["condition_id"].tolist(), meta, y_eval[eval_rows], predicted,
                            condition_means[eval_rows], control_mean, de_index_by_condition, gene_names, out_dir,
                            top_n)


def run_two_stage_pair_model(
    target_name: str,
    y: np.ndarray,
    y_eval: np.ndarray,
    condition_summary: pd.DataFrame,
    condition_means: np.ndarray,
    control_mean: np.ndarray,
    de_index_by_condition: dict[str, dict[str, list[int]]],
    gene_names: list[str],
    perturbation_genes: list[str],
    gene_kernel: np.ndarray,
    out_dir: Path,
    top_n: int,
    alphas: np.ndarray,
    var: np.ndarray,
    var_pair: np.ndarray,
    precision: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Unseen-gene model "go_two_stage_pair_model", scored on every held-out condition (unseen_single, combo_seen0,
    combo_seen1, combo_seen2). Stage 1 (ping.predict.fit_entity_kernel_ridge_extrapolation) kernel-ridge-extrapolates
    every gene's own effect from the train-split singles via the GO kernel; a single-gene condition is predicted by
    stage 1 alone. A pair is predicted by the same pair model as run_pair_model (same training data), applied to each
    gene's observed train single when it has one and its stage-1 prediction otherwise; an unseen gene has no
    correction of its own."""
    model = "go_two_stage_pair_model"
    singles, triples, single_variance, pair_variance = _train_singles_and_pairs(condition_summary, y, y_eval, var,
                                                                                var_pair)
    stage1 = fit_entity_kernel_ridge_extrapolation(perturbation_genes, gene_kernel, singles, alphas)

    eval_mask = condition_summary["split"].isin(["val", "test"]).to_numpy() & (
        condition_summary["condition"].to_numpy() != "ctrl"
    )
    eval_rows = np.flatnonzero(eval_mask)
    meta = condition_summary.iloc[eval_rows].reset_index(drop=True).copy()
    meta["condition_id"] = meta["condition"].astype(str)
    predicted = np.vstack([stage1[g] for g in meta["gene_a"]])
    double_idx = np.flatnonzero(meta["n_perturbed_genes"].to_numpy() == 2)
    if double_idx.size:
        fit = fit_pair_model(singles, triples, single_variance=single_variance, pair_variance=pair_variance,
                             precision=precision)
        effect = {g: singles.get(g, stage1[g]) for g in perturbation_genes}
        predicted[double_idx] = fit.predict(
            list(zip(meta["gene_a"].iloc[double_idx], meta["gene_b"].iloc[double_idx])), single_effects=effect)
    print(f"  [{model}] {target_name}: n_train_single={len(singles)}, n_train_pairs={len(triples)}, "
          f"n_eval_scored={len(eval_rows)}")
    return _score_and_write(model, target_name, meta["condition_id"].tolist(), meta, y_eval[eval_rows], predicted,
                            condition_means[eval_rows], control_mean, de_index_by_condition, gene_names, out_dir,
                            top_n)


def fit_and_save_precision(adata, gene_names: list[str], perturbation_genes: list[str], out_dir: Path) -> np.ndarray | None:
    """The pooled Gaussian model's precision Omega for a program-space run: ping.fit.cell_residual_precision on every
    cell (input order, residuals within each condition), as ping-fit --network-data cell-residuals and
    benchmarks/helpers/build_unified_responses.py estimate it from the same program scores. Saves precision.csv and
    partial_correlations.csv. Returns None for a gene-space run (response columns are genes), which fits no model."""
    if set(gene_names) & set(perturbation_genes):
        print("  Response columns are genes: no precision (gene-space runs only fix the split).")
        return None
    X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        omega, details = cell_residual_precision(X, adata.obs["condition"].astype(str).to_numpy())
    pd.DataFrame(omega, index=gene_names, columns=gene_names).to_csv(out_dir / "precision.csv")
    pd.DataFrame(precision_to_parcor(omega), index=gene_names, columns=gene_names).to_csv(
        out_dir / "partial_correlations.csv")
    print(f"  Pooled residuals: {X.shape[0]} cells x {X.shape[1]} programs; {details}")
    return omega


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    t_stage = time.time()

    def _checkpoint(label: str) -> None:
        nonlocal t_stage
        now = time.time()
        print(f"  [timing] {label}: {now - t_stage:.1f}s")
        t_stage = now

    if args.normalization == "pflog":
        import scipy.sparse as _sp
        adata = sc.read_h5ad(args.adata)  # full load needed for scclr
        _checkpoint("h5ad load")
        if "counts" not in adata.layers:
            raise ValueError("pflog requires adata.layers['counts'] (raw integer counts).")
        X_raw = adata.layers["counts"]
        # Left sparse deliberately: scclr's Rust backend takes CSR directly
        # and is what it converts to internally anyway -- densifying here first
        # forces a huge redundant dense allocation (this matrix is ~28GB dense
        # for the full Norman population) that then gets converted straight
        # back to sparse by scclr's own wrapper, for no benefit.
        if not _sp.issparse(X_raw):
            X_raw = np.array(X_raw, dtype=np.float64)
        print(f"Applying pflog (scclr) normalization to raw counts ({X_raw.shape}) ...")
        X_pflog = normalize_matrix(X_raw, "pflog")
        adata.X = _sp.csr_matrix(X_pflog)
        print("pflog normalization applied.")
        _checkpoint("pflog normalization")
    elif args.normalization == "logcp10k":
        import scipy.sparse as _sp
        adata = sc.read_h5ad(args.adata)  # full load, matches the pflog branch above
        _checkpoint("h5ad load")
        if "counts" not in adata.layers:
            raise ValueError("logcp10k requires adata.layers['counts'] (raw integer counts).")
        X_raw = adata.layers["counts"]
        if not _sp.issparse(X_raw):
            X_raw = _sp.csr_matrix(X_raw)
        print(f"Applying log1p(CP10K) normalization to raw counts ({X_raw.shape}) ...")
        adata.X = normalize_matrix(X_raw, "logcp10k", keep_sparse=True)
        print("logcp10k normalization applied.")
        _checkpoint("logcp10k normalization")
    else:
        # 'none': trust adata.X as already the correct representation (e.g. a
        # program-score h5ad from prepare_norman_program_scores.py -- those
        # values are NMF program scores, not raw counts, and must not be
        # re-normalized here).
        # Full (non-backed) load: newer anndata versions return backed sparse
        # reads as an internal _CSRDataset wrapper that scipy.sparse.issparse()
        # does not recognize, which breaks condition_summaries's sparse branch.
        adata = sc.read_h5ad(args.adata)
        _checkpoint("h5ad load")
    available_conditions = set(adata.obs["condition"].astype(str).unique().tolist())
    if args.split_conditions_csv is None:
        condition_order = sorted(available_conditions)
    else:
        split_conditions = pd.read_csv(args.split_conditions_csv, usecols=["condition"])
        condition_order = sorted(split_conditions["condition"].astype(str).unique().tolist())
        missing_conditions = sorted(set(condition_order) - available_conditions)
        if missing_conditions:
            raise ValueError(f"Split table conditions are absent from AnnData: {missing_conditions[:5]}")
    if "ctrl" not in condition_order:
        raise ValueError("Norman benchmark requires a ctrl condition")
    control_idx = condition_order.index("ctrl")
    gene_names = (
        adata.var["gene_name"].astype(str).tolist()
        if "gene_name" in adata.var
        else adata.var_names.astype(str).tolist()
    )
    gene_id_to_idx = {gene_id: idx for idx, gene_id in enumerate(adata.var.index.astype(str).tolist())}
    means, pooled_var, n_cells = condition_summaries(adata, condition_order, "condition")
    pooled_var = np.maximum(pooled_var, np.finfo(float).eps)
    condition_summary = pd.DataFrame([
        {
            "condition": c,
            "n_cells": int(n_cells[i]),
            "n_perturbed_genes": len(condition_genes(c)),
            "gene_a": condition_genes(c)[0] if len(condition_genes(c)) >= 1 else "",
            "gene_b": condition_genes(c)[1] if len(condition_genes(c)) >= 2 else "",
        }
        for i, c in enumerate(condition_order)
    ])
    if args.split_conditions_csv is None:
        condition_summary, subgroup_table = add_gears_split(
            adata,
            condition_summary,
            args.seed,
            args.train_gene_set_size,
            args.combo_seen2_train_frac,
        )
        split_source = "DataSplitter"
    else:
        condition_summary, subgroup_table = add_existing_gears_split(
            condition_summary,
            args.split_conditions_csv,
            args.split_subgroup_pkl,
        )
        split_source = str(args.split_conditions_csv)
    _checkpoint("condition_summaries + split")
    # Responses against the control cells of each condition's own batches (ping.predict.expected_matched_response,
    # the response of the drug benchmarks; one cell type here), shrunk with a prior variance estimated from the
    # train-split single-gene responses only.
    obs_condition = adata.obs["condition"].astype(str).to_numpy()
    raw, _, reference_factor = expected_matched_responses(
        adata, condition_order, np.flatnonzero(obs_condition == "ctrl"), "condition", args.batch_col,
        args.cell_type_col)
    raw[control_idx] = 0.0
    sampling_var = pooled_var.reshape(1, -1) * (1.0 / np.maximum(n_cells, 1.0) + reference_factor).reshape(-1, 1)
    prior_rows = np.flatnonzero((condition_summary["split"].to_numpy() == "train")
                                & (condition_summary["n_perturbed_genes"].to_numpy() == 1))
    eb, weights, _ = normal_normal_shrinkage(raw, sampling_var, prior_rows=prior_rows)
    posterior_var = weights * sampling_var
    effect_rows = np.array([i for i in range(len(condition_order)) if i != control_idx], dtype=int)
    eb_details = {
        "prior_variance_from": "train-split single-gene responses",
        "n_prior_conditions": int(prior_rows.size),
        "control_reference": f"batch-matched ({args.batch_col})",
        "mean_shrinkage_weight": float(np.mean(weights[effect_rows])),
        "median_shrinkage_weight": float(np.median(weights[effect_rows])),
        "min_shrinkage_weight": float(np.min(weights[effect_rows])),
        "max_shrinkage_weight": float(np.max(weights[effect_rows])),
    }
    control_mean = means[control_idx]

    de_index_by_condition = de_indices_by_condition(adata, condition_order, gene_id_to_idx)

    _checkpoint("EB shrinkage + DE index")
    design, perturbation_genes, _gene_sets = build_genetic_design(condition_summary)
    go_kernel = build_gene_kernel_from_go(args.go, perturbation_genes)

    print("Fitting PING precision matrix (cell residuals)...")
    precision = fit_and_save_precision(adata, gene_names, perturbation_genes, out_dir)
    _checkpoint("fit_and_save_precision (GraphicalLassoCV)")

    alphas = parse_alphas(args.alphas)
    train_idx = np.flatnonzero(condition_summary["split"].to_numpy() == "train")
    eval_idx = np.flatnonzero(condition_summary["split"].isin(["val", "test"]).to_numpy())
    if train_idx.size < 3 or eval_idx.size == 0:
        raise ValueError("GEARS split did not produce enough training/evaluation conditions")

    condition_summary.to_csv(out_dir / "condition_summary.csv", index=False)
    subgroup_table.to_csv(out_dir / "gears_split_subgroups.csv", index=False)
    pd.DataFrame(means, index=condition_order, columns=gene_names).to_csv(out_dir / "condition_means.csv")
    pd.DataFrame(raw, index=condition_order, columns=gene_names).to_csv(out_dir / "relative_response_raw.csv")
    pd.DataFrame(eb, index=condition_order, columns=gene_names).to_csv(out_dir / "relative_response_eb.csv")
    pd.DataFrame(sampling_var, index=condition_order, columns=gene_names).to_csv(
        out_dir / "response_sampling_variance.csv")
    pd.DataFrame(weights, index=condition_order, columns=gene_names).to_csv(out_dir / "effect_shrinkage_weights.csv")
    pd.DataFrame(design, index=condition_order, columns=perturbation_genes).to_csv(out_dir / "perturbation_design.csv")
    pd.DataFrame(go_kernel, index=perturbation_genes, columns=perturbation_genes).to_csv(out_dir / "go_gene_kernel.csv")
    _checkpoint("kernel construction + intermediate CSV writes")

    if precision is None:
        # Gene-space response: the precision covers the design genes only, so the pair model (fit in the precision
        # metric of the whole response space) is not defined here. Such runs exist to fix the GEARS split for the
        # program-space runs, which read condition_summary.csv from them.
        print("Response space is not covered by the precision (gene-space run): split and condition files "
              "written, no models fit.")
        (out_dir / "summary.json").write_text(json.dumps({
            "method": "PING genetic perturbation (split and condition summaries only)", "adata": args.adata,
            "split": "GEARS simulation", "split_source": split_source, "seed": args.seed,
            "n_conditions": int(len(condition_order)), "models": [],
            "elapsed_seconds": round(time.time() - started, 1)}, indent=2) + "\n")
        return

    metric_tables = []
    summary_tables = []
    gears_metric_tables = []
    # PING (EB): EB-shrunk single effects, scored against the raw responses. "pair_model" covers combo_seen2,
    # "go_two_stage_pair_model" every held-out condition (identical to "pair_model" on combo_seen2 pairs). Both are
    # fit in the metric of the precision estimated above from the same cells.
    model_runs = {
        "pair_model": lambda: run_pair_model(
            "eb", eb, raw, condition_summary, means, control_mean, de_index_by_condition, gene_names, out_dir,
            args.top_n, posterior_var, sampling_var, precision),
        "go_two_stage_pair_model": lambda: run_two_stage_pair_model(
            "eb", eb, raw, condition_summary, means, control_mean, de_index_by_condition, gene_names,
            perturbation_genes, go_kernel, out_dir, args.top_n, alphas, posterior_var, sampling_var, precision),
    }
    for model, run in model_runs.items():
        t_model = time.time()
        metrics, summary, gears_metrics = run()
        metric_tables.append(metrics)
        summary_tables.append(summary)
        gears_metric_tables.append(gears_metrics)
        print(f"  [timing] {model}: {time.time() - t_model:.1f}s")
    _checkpoint("model fits + per-condition scoring + CSV writes")

    metrics_all = pd.concat(metric_tables, ignore_index=True)
    summary_all = pd.concat(summary_tables, ignore_index=True)
    gears_metrics_all = pd.concat(gears_metric_tables, ignore_index=True)
    gears_summary_all = summarize_gears_metrics(gears_metrics_all)
    metrics_all.to_csv(out_dir / "prediction_metrics_by_condition.csv", index=False)
    summary_all.to_csv(out_dir / "prediction_metrics_summary.csv", index=False)
    gears_metrics_all.to_csv(out_dir / "gears_style_expression_metrics_by_condition.csv", index=False)
    gears_summary_all.to_csv(out_dir / "gears_style_expression_metrics_summary.csv", index=False)
    _checkpoint("final CSV writes")

    split_counts = (
        condition_summary.groupby(["split", "n_perturbed_genes"], observed=False)
        .size()
        .reset_index(name="n_conditions")
    )
    summary_json = {
        "method": "PING genetic perturbation kernel ridge",
        "adata": args.adata,
        "go": args.go,
        "split": "GEARS simulation",
        "split_source": split_source,
        "seed": args.seed,
        "elapsed_seconds": round(time.time() - started, 1),
        "train_gene_set_size": args.train_gene_set_size,
        "combo_seen2_train_frac": args.combo_seen2_train_frac,
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "n_conditions": int(len(condition_order)),
        "n_perturbation_genes": int(len(perturbation_genes)),
        "split_counts": split_counts.to_dict(orient="records"),
        "models": list(model_runs),
        "effect_shrinkage": eb_details,
        "gears_style_evaluation": {
            "prediction_target": "post_perturbation_condition_mean_expression",
            "prediction_formula": "predicted_mean_expression = train_control_mean_expression + predicted_perturbation_response",
            "control_condition": "ctrl",
            "primary_target": "eb",
            "primary_model": "go_two_stage_pair_model",
            "metrics_by_condition_file": "gears_style_expression_metrics_by_condition.csv",
            "metrics_summary_file": "gears_style_expression_metrics_summary.csv",
        },
        "primary_model": "go_two_stage_pair_model",
        "primary_rows": summary_all[
            (summary_all["target"] == "eb")
            & (summary_all["model"] == "go_two_stage_pair_model")
            & (summary_all["stratum"].isin(["test", "test_single", "test_pair", "combo_seen0", "combo_seen1", "combo_seen2", "unseen_single"]))
        ].to_dict(orient="records"),
        "primary_gears_style_rows": gears_summary_all[
            (gears_summary_all["target"] == "eb")
            & (gears_summary_all["model"] == "go_two_stage_pair_model")
            & (gears_summary_all["stratum"].isin(["test", "test_single", "test_pair", "combo_seen0", "combo_seen1", "combo_seen2", "unseen_single"]))
        ].to_dict(orient="records"),
    }
    with open(out_dir / "summary.json", "w") as handle:
        json.dump(summary_json, handle, indent=2)

    print(summary_all.to_string(index=False))
    print("\nGEARS-style expression metrics")
    print(gears_summary_all.to_string(index=False))


if __name__ == "__main__":
    main()
