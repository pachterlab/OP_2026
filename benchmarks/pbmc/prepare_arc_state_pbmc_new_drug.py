#!/usr/bin/env python3
"""Prepare the full PBMC new-drug split for ARC/STATE.

The output is a small program-space AnnData, a STATE TOML split file, and a
torch perturbation-feature dictionary. Drug perturbations use the same Morgan
fingerprints as PING's new-drug benchmark; two-drug perturbations use the sum of component
fingerprints, matching the additive perturbation encoding used by STATE-style
models.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch

from pbmc_utils import choose_condition_cells, dense
from run_chemcpa_full_new_drug_panel import derive_missing_obs_columns, normalize_raw_counts

CONTROL_PERT = "ctrl"
PAIR_DELIM = "__PLUS__"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="../../data/drug_profiling_raw_counts.h5ad")
    parser.add_argument(
        "--metadata",
        default="../../pbmc_drug_profiling_descriptor_inputs/full_panel_descriptor_metadata.csv",
    )
    parser.add_argument(
        "--fingerprints",
        default="../../pbmc_drug_profiling_descriptor_inputs/drug_morgan_fingerprints.csv",
    )
    parser.add_argument(
        "--heldout-drugs",
        required=True,
        help="CSV with 'heldout_drug' column (e.g. from run_ping_new_drug_pbmc.py).",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--condition-col", default="condition_id")
    parser.add_argument("--batch-col", default="batch_match")
    parser.add_argument("--cell-type-col", default="cell_type_coarse")
    parser.add_argument("--cells-per-condition", type=int, default=40)
    parser.add_argument("--n-val-perts", type=int, default=40)
    parser.add_argument(
        "--positive-shift",
        default="0",
        help=(
            "Add a constant to all program coordinates before STATE training. "
            "Use 'auto' to shift the minimum value to 0.01. The shift cancels "
            "when responses are computed as treated minus control."
        ),
    )
    parser.add_argument(
        "--standardize",
        action="store_true",
        help="Z-score program coordinates using non-test perturbation cells before applying any positive shift.",
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def pair_pert_name(drug_a: str, drug_b: str) -> str:
    return PAIR_DELIM.join(sorted([str(drug_a), str(drug_b)]))


def perturbation_name(row: pd.Series) -> str:
    role = str(row["panel_role"])
    if role == "control":
        return CONTROL_PERT
    if role == "single":
        return str(row["drug_a"])
    if role == "pair":
        return pair_pert_name(str(row["drug_a"]), str(row["drug_b"]))
    raise ValueError(f"Unexpected role: {role!r}")


def toml_string(value: str) -> str:
    return json.dumps(str(value))


def toml_list(values: list[str]) -> str:
    return "[" + ", ".join(toml_string(value) for value in values) + "]"


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    metadata = pd.read_csv(args.metadata).fillna("")
    for col in ["sample_id", "panel_role", "drug_a", "drug_b", "drug_category_a", "drug_category_b"]:
        metadata[col] = metadata[col].astype(str)
    metadata = metadata[metadata["panel_role"].isin(["control", "single", "pair"])].copy()

    fingerprints = pd.read_csv(args.fingerprints, index_col=0)
    fingerprints.index = fingerprints.index.astype(str)
    fingerprints = fingerprints.apply(pd.to_numeric).astype(np.float32)
    descriptor_drugs = set(fingerprints.index)
    keep_meta = (
        (metadata["panel_role"] == "control")
        | ((metadata["panel_role"] == "single") & metadata["drug_a"].isin(descriptor_drugs))
        | (
            (metadata["panel_role"] == "pair")
            & metadata["drug_a"].isin(descriptor_drugs)
            & metadata["drug_b"].isin(descriptor_drugs)
        )
    )
    metadata = metadata[keep_meta].copy()
    metadata["state_pert"] = metadata.apply(perturbation_name, axis=1)

    heldout_df = pd.read_csv(args.heldout_drugs)
    heldout_drugs = sorted(heldout_df.iloc[:, 0].astype(str).tolist())
    heldout_set = set(heldout_drugs)

    prediction_rows: list[dict[str, object]] = []
    test_perts: set[str] = set()
    single_meta = metadata[(metadata["panel_role"] == "single") & metadata["drug_a"].isin(heldout_set)]
    for drug, group in single_meta.groupby("drug_a", observed=False):
        state_pert = str(drug)
        test_perts.add(state_pert)
        prediction_rows.append(
            {
                "condition_id": f"holdout:{drug}__single",
                "state_pert": state_pert,
                "source_condition_id": ";".join(sorted(group["sample_id"].astype(str))),
                "prediction_role": "single",
                "heldout_drug": str(drug),
                "known_partner": "",
                "drug_a": str(drug),
                "drug_b": "",
                "category_a": str(group["drug_category_a"].iloc[0]),
                "category_b": "",
                "category_pair": "",
                "combo_key": str(drug),
                "n_source_conditions": int(len(group)),
                "n_heldout_components": 1,
            }
        )

    pair_meta = metadata[
        (metadata["panel_role"] == "pair")
        & (metadata["drug_a"].isin(heldout_set) | metadata["drug_b"].isin(heldout_set))
    ]
    for _, row in pair_meta.sort_values("sample_id").iterrows():
        drug_a = str(row["drug_a"])
        drug_b = str(row["drug_b"])
        state_pert = str(row["state_pert"])
        held_components = [drug for drug in [drug_a, drug_b] if drug in heldout_set]
        test_perts.add(state_pert)
        for heldout_drug in held_components:
            known_partner = drug_b if heldout_drug == drug_a else drug_a
            prediction_rows.append(
                {
                    "condition_id": f"holdout:{heldout_drug}__pair:{row['sample_id']}",
                    "state_pert": state_pert,
                    "source_condition_id": str(row["sample_id"]),
                    "prediction_role": "pair",
                    "heldout_drug": heldout_drug,
                    "known_partner": known_partner if known_partner not in heldout_set else "",
                    "drug_a": drug_a,
                    "drug_b": drug_b,
                    "category_a": str(row["drug_category_a"]),
                    "category_b": str(row["drug_category_b"]),
                    "category_pair": "|".join(sorted([str(row["drug_category_a"]), str(row["drug_category_b"])])),
                    "combo_key": "|".join(sorted([drug_a, drug_b])),
                    "n_source_conditions": 1,
                    "n_heldout_components": int(len(held_components)),
                }
            )

    all_perts = sorted(metadata["state_pert"].unique())
    train_candidate_perts = [pert for pert in all_perts if pert not in test_perts and pert != CONTROL_PERT]
    rng = np.random.default_rng(args.seed)
    n_val = min(args.n_val_perts, len(train_candidate_perts))
    val_perts = sorted(rng.choice(train_candidate_perts, size=n_val, replace=False).tolist()) if n_val else []

    adata = ad.read_h5ad(args.input)
    adata.obs_names_make_unique()
    # target_sum=1e4 (CP10K), matching chemCPA/biolord and the project-wide
    # logcp10k convention. ARC/STATE's own state/_cli/_tx/_preprocess_train.py
    # does call sc.pp.normalize_total(adata) with no target_sum (median
    # library size) -- but that's a bare, uncommented default in a small
    # generic HVG-selection utility, not a documented, paper-justified
    # methodological choice (no rationale in the source, and this utility
    # isn't necessarily on the code path our own precomputed X_state
    # embedding takes). Not a strong enough basis to special-case
    # ARC/STATE's normalization away from every other baseline.
    normalize_raw_counts(adata, target_sum=1e4)
    adata.obs = derive_missing_obs_columns(adata.obs, args)
    condition = adata.obs[args.condition_col].astype(str)
    meta_by_condition = metadata.set_index("sample_id")
    keep = condition.isin(meta_by_condition.index).to_numpy()
    adata = adata[keep].copy()
    condition = adata.obs[args.condition_col].astype(str)

    adata.obs["state_pert"] = condition.map(meta_by_condition["state_pert"]).astype(str).to_numpy()
    adata.obs["state_condition_id"] = condition.astype(str).to_numpy()
    adata.obs["state_batch"] = adata.obs[args.batch_col].astype(str).to_numpy()
    adata.obs["state_cell_type"] = adata.obs[args.cell_type_col].astype(str).to_numpy()
    adata.obs["state_panel_role"] = condition.map(meta_by_condition["panel_role"]).astype(str).to_numpy()

    if args.cells_per_condition > 0:
        selected = choose_condition_cells(adata.obs, "state_condition_id", args.cells_per_condition, args.seed)
        adata = adata[selected].copy()

    x = dense(adata.X).astype(np.float32)
    if args.standardize:
        train_like = ~adata.obs["state_pert"].astype(str).isin(test_perts).to_numpy()
        if not np.any(train_like):
            raise ValueError("Cannot standardize STATE inputs without non-test cells")
        center = x[train_like].mean(axis=0)
        scale = x[train_like].std(axis=0)
        scale[~np.isfinite(scale) | (scale <= 1e-8)] = 1.0
        x = (x - center) / scale
    else:
        center = np.zeros(x.shape[1], dtype=np.float32)
        scale = np.ones(x.shape[1], dtype=np.float32)
    if str(args.positive_shift).lower() == "auto":
        positive_shift = max(0.0, float(-np.nanmin(x) + 0.01))
    else:
        positive_shift = float(args.positive_shift)
    if positive_shift:
        x = x + np.float32(positive_shift)
    adata.X = x
    adata.obsm["X_state"] = x.copy()
    pd.DataFrame(
        {
            "program": [f"P{i:02d}" for i in range(1, x.shape[1] + 1)],
            "center": center,
            "scale": scale,
            "positive_shift": positive_shift,
            "standardized": bool(args.standardize),
        }
    ).to_csv(out / "feature_standardization.csv", index=False)
    for col in ["state_pert", "state_condition_id", "state_batch", "state_cell_type", "state_panel_role"]:
        adata.obs[col] = adata.obs[col].astype("category")

    adata_path = out / "state_pbmc_holdout50_program_scores.h5ad"
    adata.write_h5ad(adata_path)

    feature_dim = fingerprints.shape[1]
    feature_dict: dict[str, torch.Tensor] = {CONTROL_PERT: torch.zeros(feature_dim, dtype=torch.float32)}
    for _, row in metadata.drop_duplicates("state_pert").iterrows():
        state_pert = str(row["state_pert"])
        role = str(row["panel_role"])
        if role == "control":
            continue
        if role == "single":
            feature = fingerprints.loc[str(row["drug_a"])].to_numpy(dtype=np.float32)
        elif role == "pair":
            feature = (
                fingerprints.loc[str(row["drug_a"])].to_numpy(dtype=np.float32)
                + fingerprints.loc[str(row["drug_b"])].to_numpy(dtype=np.float32)
            )
        else:
            continue
        feature_dict[state_pert] = torch.as_tensor(feature, dtype=torch.float32)
    feature_path = out / "state_perturbation_features.pt"
    torch.save(feature_dict, feature_path)

    cell_types = sorted(adata.obs["state_cell_type"].astype(str).unique())
    toml_lines = [
        "[datasets]",
        f"pbmc = {toml_string(str(adata_path.resolve()))}",
        "",
        "[training]",
        'pbmc = "train"',
        "",
    ]
    for cell_type in cell_types:
        toml_lines.extend(
            [
                f"[fewshot.{toml_string('pbmc.' + cell_type)}]",
                f"val = {toml_list(val_perts)}",
                f"test = {toml_list(sorted(test_perts))}",
                "",
            ]
        )
    toml_path = out / "state_split.toml"
    toml_path.write_text("\n".join(toml_lines))

    prediction_conditions = pd.DataFrame(prediction_rows).sort_values("condition_id")
    prediction_conditions.to_csv(out / "prediction_conditions.csv", index=False)
    pd.DataFrame({"heldout_drug": heldout_drugs}).to_csv(out / "heldout_drugs.csv", index=False)
    pd.DataFrame({"validation_perturbation": val_perts}).to_csv(out / "validation_perturbations.csv", index=False)

    summary = {
        "input": args.input,
        "output_dir": str(out),
        "adata": str(adata_path),
        "toml": str(toml_path),
        "perturbation_features": str(feature_path),
        "n_cells": int(adata.n_obs),
        "n_programs": int(adata.n_vars),
        "n_conditions": int(adata.obs["state_condition_id"].nunique()),
        "n_state_perturbations": int(len(all_perts)),
        "n_test_perturbations": int(len(test_perts)),
        "n_validation_perturbations": int(len(val_perts)),
        "n_prediction_conditions": int(len(prediction_conditions)),
        "standardized": bool(args.standardize),
        "positive_shift": float(positive_shift),
        "heldout_drugs": heldout_drugs,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
