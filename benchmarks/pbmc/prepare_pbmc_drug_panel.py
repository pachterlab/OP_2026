#!/usr/bin/env python3
"""Prepare a focused PBMC drug-panel validation subset.

The D-SPIN paper highlights a 12-drug PBMC panel with single-drug and pairwise
combination profiling under CD3 stimulation. This script extracts those samples
plus matched CD3 controls from the downloaded drug-profiling AnnData, samples a
fixed number of cells per condition, logCP10K-normalizes raw counts, and keeps
every gene expressed in at least --min-gene-cells cells: the baselines train on
this full gene space, and PING's program discovery weights its genes
(ping.fit.gene_program_weights, the rule every dataset uses).
"""

from __future__ import annotations

__import__("sys").path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "scripts"))

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from sparse_utils import as_csr_float

from ping.fit import normalize_matrix


DRUGS = [
    ("Dasatinib", "strong_inhibitor", ["Dasatinib"]),
    ("Bosutinib", "strong_inhibitor", ["Bosutinib (SKI-606)"]),
    (
        "Cerdulatinib",
        "strong_inhibitor",
        ["Cerdulatinib (PRT062070 and PRT2070)", "Cerdulatinib (PRT062070, PRT2070)"],
    ),
    ("Tacrolimus", "strong_inhibitor", ["Tacrolimus (FK506)"]),
    (
        "Temsirolimus",
        "weak_inhibitor",
        ["Temsirolimus (CCI-779 and NSC 683864)", "Temsirolimus (CCI-779, NSC 683864)"],
    ),
    ("Halcinonide", "glucocorticoid", ["Halcinonide"]),
    ("Motolimod", "m1_macrophage_inducer", ["Motolimod (VTX-2337)"]),
    (
        "Vorinostat",
        "epigenetic_modifier",
        ["Vorinostat (SAHA and MK0683)", "Vorinostat (SAHA, MK0683)"],
    ),
    ("Belinostat", "epigenetic_modifier", ["Belinostat (PXD101)"]),
    ("Bortezomib", "toxicant", ["Bortezomib (PS-341)"]),
    ("Forsythin", "other", ["Forsythin"]),
    ("Naproxen Sodium", "other", ["Naproxen Sodium"]),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/drug_profiling_raw_counts.h5ad")
    parser.add_argument("--output", default="data/pbmc_drug_panel_cd3.h5ad")
    parser.add_argument("--sample-metadata-output", default="data/pbmc_drug_panel_cd3.samples.csv")
    parser.add_argument("--summary-output", default="data/pbmc_drug_panel_cd3.summary.json")
    parser.add_argument("--sample-col", default="sample_id")
    parser.add_argument("--batch-col", default="batch")
    parser.add_argument("--cell-type-col", default="cell_type_coarse")
    parser.add_argument(
        "--include-cell-types",
        default="",
        help=(
            "Optional comma-separated coarse cell types retained before sampling. "
            "Empty means retain all coarse classes before applying --exclude-cell-types."
        ),
    )
    parser.add_argument(
        "--exclude-cell-types",
        default="OOEP_T_Cell,OOEP_Mono,OOEP_B-cell,RBC,Plasma_B_cell,TM_Doublet",
        help="Comma-separated fine cell_type labels removed before sampling.",
    )
    parser.add_argument("--cells-per-sample", type=int, default=200)
    parser.add_argument("--min-cells-per-sample", type=int, default=50)
    parser.add_argument("--min-gene-cells", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def alias_maps() -> tuple[dict[str, str], dict[str, str]]:
    alias_to_drug = {}
    drug_to_category = {}
    for drug, category, aliases in DRUGS:
        drug_to_category[drug] = category
        for alias in aliases:
            alias_to_drug[alias] = drug
    return alias_to_drug, drug_to_category


def classify_sample(sample_id: str) -> dict[str, object] | None:
    alias_to_drug, drug_to_category = alias_maps()
    if sample_id.startswith("CONTROL_CD3"):
        return {
            "sample_id": sample_id,
            "panel_role": "control",
            "drug_a": "",
            "drug_b": "",
            "drug_category_a": "",
            "drug_category_b": "",
            "drug_set": "",
        }
    if not sample_id.endswith("_CD3"):
        return None
    base = sample_id[: -len("_CD3")]
    if "nM" in base:
        return None
    parts = base.split("_")
    if len(parts) not in {1, 2}:
        return None
    drugs = []
    for part in parts:
        if part not in alias_to_drug:
            return None
        drugs.append(alias_to_drug[part])
    if len(set(drugs)) != len(drugs):
        return None
    drugs = sorted(drugs)
    categories = [drug_to_category[drug] for drug in drugs]
    return {
        "sample_id": sample_id,
        "panel_role": "single" if len(drugs) == 1 else "pair",
        "drug_a": drugs[0],
        "drug_b": drugs[1] if len(drugs) == 2 else "",
        "drug_category_a": categories[0],
        "drug_category_b": categories[1] if len(categories) == 2 else "",
        "drug_set": "+".join(drugs),
    }


def canonical_condition_id(sample_id: str) -> str:
    """Collapse the two drug orderings of an unordered pair to one condition.

    A drug pair (A, B) can appear in the source data as both ``A_B_CD3`` and
    ``B_A_CD3``; these are the same unordered perturbation and must be pooled
    into a single condition, otherwise that pair is double-counted relative to
    every other pair (see the Dasatinib/Halcinonide case).  Sorting the two
    drug tokens makes both orderings map to the same id.  Non-pair samples
    (singles, controls) are returned unchanged.
    """
    meta = classify_sample(sample_id)
    if meta is None or meta["panel_role"] != "pair" or not sample_id.endswith("_CD3"):
        return sample_id
    base = sample_id[: -len("_CD3")]
    parts = base.split("_")
    if len(parts) != 2:
        return sample_id
    return "_".join(sorted(parts)) + "_CD3"


def prevalent_genes(counts, min_gene_cells: int) -> np.ndarray:
    """Indices of genes expressed in at least ``min_gene_cells`` cells, in input order."""
    selected = np.flatnonzero(np.asarray(counts.getnnz(axis=0)).reshape(-1) >= min_gene_cells)
    if not len(selected):
        raise ValueError("no genes pass --min-gene-cells")
    return selected


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    include_cell_types = {part.strip() for part in args.include_cell_types.split(",") if part.strip()}
    exclude_cell_types = {part.strip() for part in args.exclude_cell_types.split(",") if part.strip()}

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    backed = ad.read_h5ad(input_path, backed="r")
    obs = backed.obs.reset_index(drop=False).rename(columns={"index": "_obs_name"})
    obs["_row_index"] = np.arange(backed.n_obs)
    obs[args.sample_col] = obs[args.sample_col].astype(str)
    # Canonicalize unordered drug pairs so both orderings pool into one
    # condition before per-sample subsampling and panel construction.
    obs[args.sample_col] = obs[args.sample_col].map(canonical_condition_id)

    panel_rows = []
    for sample in pd.unique(obs[args.sample_col]):
        meta = classify_sample(str(sample))
        if meta is not None:
            panel_rows.append(meta)
    panel = pd.DataFrame(panel_rows)
    if panel.empty:
        raise ValueError("no panel samples found")

    obs = obs[obs[args.sample_col].isin(set(panel["sample_id"]))].copy()
    if include_cell_types:
        if args.cell_type_col not in obs:
            raise ValueError(f"cell type column {args.cell_type_col!r} not found")
        obs = obs[obs[args.cell_type_col].astype(str).isin(include_cell_types)].copy()
    if exclude_cell_types:
        if "cell_type" not in obs:
            raise ValueError("cell_type column not found for --exclude-cell-types")
        obs = obs[~obs["cell_type"].astype(str).isin(exclude_cell_types)].copy()

    counts_by_sample = obs[args.sample_col].value_counts()
    eligible_samples = counts_by_sample[counts_by_sample >= args.min_cells_per_sample].index.astype(str).tolist()
    panel = panel[panel["sample_id"].isin(eligible_samples)].copy()
    if panel.empty:
        raise ValueError("no panel samples pass --min-cells-per-sample")

    selected_rows = []
    for sample in panel["sample_id"]:
        row_idx = obs.loc[obs[args.sample_col] == sample, "_row_index"].to_numpy()
        if args.cells_per_sample > 0 and len(row_idx) > args.cells_per_sample:
            row_idx = rng.choice(row_idx, size=args.cells_per_sample, replace=False)
        selected_rows.append(row_idx)
    selected_rows = np.sort(np.concatenate(selected_rows))

    adata = backed[selected_rows, :].to_memory()
    backed.file.close()
    adata.obs_names_make_unique()

    # adata.obs is materialized from the backed file and still holds the raw
    # (unsorted) sample ids, so canonicalize here as well to match the panel
    # index built from canonicalized ids above.
    adata.obs[args.sample_col] = adata.obs[args.sample_col].astype(str).map(canonical_condition_id)

    panel_lookup = panel.set_index("sample_id")
    for col in ["panel_role", "drug_a", "drug_b", "drug_category_a", "drug_category_b", "drug_set"]:
        adata.obs[col] = adata.obs[args.sample_col].astype(str).map(panel_lookup[col]).fillna("")
    adata.obs["if_control"] = adata.obs["panel_role"].astype(str) == "control"

    counts = as_csr_float(adata.X)
    log_matrix = normalize_matrix(counts, "logcp10k", keep_sparse=True)
    selected_genes = prevalent_genes(counts, args.min_gene_cells)
    adata = adata[:, selected_genes].copy()
    adata.X = log_matrix[:, selected_genes].copy()
    adata.layers["counts"] = counts[:, selected_genes].copy()
    if "gene_name" in adata.var:
        adata.var_names = adata.var["gene_name"].astype(str).to_numpy()
        adata.var_names_make_unique()

    sample_counts = (
        adata.obs.groupby(
            [args.sample_col, args.batch_col, "panel_role", "drug_a", "drug_b", "drug_category_a", "drug_category_b"],
            observed=True,
        )
        .size()
        .rename("n_cells")
        .reset_index()
        .sort_values(["panel_role", args.sample_col, args.batch_col])
    )
    sample_counts.to_csv(args.sample_metadata_output, index=False)

    summary = {
        "input": str(input_path),
        "output": str(output_path),
        "sample_metadata_output": args.sample_metadata_output,
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "n_samples": int(adata.obs[args.sample_col].nunique()),
        "n_control_samples": int((panel["panel_role"] == "control").sum()),
        "n_single_drug_samples": int((panel["panel_role"] == "single").sum()),
        "n_pair_samples": int((panel["panel_role"] == "pair").sum()),
        "include_cell_types": sorted(include_cell_types),
        "exclude_cell_types": sorted(exclude_cell_types),
        "cells_per_sample": int(args.cells_per_sample),
        "min_cells_per_sample": int(args.min_cells_per_sample),
        "min_gene_cells": int(args.min_gene_cells),
        "seed": int(args.seed),
    }
    adata.uns["pbmc_drug_panel"] = summary
    adata.write_h5ad(output_path)
    Path(args.summary_output).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
