#!/usr/bin/env python3
"""Compute ONE canonical observed program-space response per (dataset, task,
seed) so every method is scored against an identical ground truth instead of
each re-deriving its own.

Why: every benchmark method
(CPA/chemCPA/scGen/CellFlow/PerturbNet/biolord/PING) writes
its own ``observed_response.csv`` -- ``cell_matched_response`` with its own
seeded matched-control draw, its own optional per-condition cell
subsampling, and (for the projected baselines) its own projection -- so the
methods' own observed responses differ from one another (PBMC all-pairs
observeds correlate ~0.99 not 1.0 between methods).

This script writes ``results/_canonical/<name>_observed_seed{seed}.csv``
(held-out conditions x programs). ``project_gene_response_to_programs.py``
(``--canonical-observed``) and the scoring layer read it verbatim; each
method still projects its OWN predicted response.

The canonical observed is the expected matched-control response
(``ping.predict.expected_matched_response``: the mean of the condition's
cells minus the mean of their batch- and cell-type-matched controls, with
no random draw), computed on the FULL panel (all cells, no per-condition
cap), in the panel h5ad's ``.X`` normalization, then projected into PING's
program space via the SAME ``gene_program_loadings.csv`` /
``gene_nmf_scale.csv`` linear map every baseline's own projection uses.
When an output condition lists several panel conditions
(``--source-conditions-col``, e.g. a drug's several samples) their cells
are pooled. This is the ground-truth definition of every drug task; the
drug-pair tasks read it from ``build_unified_responses.py``'s
``<ds>_condition_responses.csv``, the same response computed on the
program scores. ``.X`` must already be the normalization PING's programs were
fit on (``normalization: none`` on a logcp10k ``.X``, or
``--normalization logcp10k`` on raw counts).

Held-out condition set: taken verbatim from an existing method's
``prediction_conditions.csv`` (``--conditions-from``) -- every method in a
given task shares the same held-out set, so any one of them defines it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from ping.fit import project_response_to_programs
from ping.predict import expected_matched_response
from ping.predict.conditions import build_condition_index, build_control_lookup


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--panel-h5ad", required=True, help="Raw panel h5ad; .X in the normalization PING's programs were fit on (logcp10k).")
    p.add_argument("--loadings", required=True, help="gene_program_loadings.csv from ping.fit (programs x genes).")
    p.add_argument("--scale", required=True, help="gene_nmf_scale.csv from ping.fit (per-gene scale).")
    p.add_argument("--conditions-from", required=True,
                   help="A method's prediction_conditions.csv (or observed_response.csv) defining the held-out condition set + order.")
    p.add_argument("--output", required=True, help="e.g. results/_canonical/pbmc_all_pairs_observed_seed0.csv")
    p.add_argument("--condition-col", default="sample_id")
    p.add_argument("--batch-col", default="well")
    p.add_argument("--cell-type-col", default="cell_type")
    p.add_argument("--control-regex", default="^control$")
    # Options the PBMC new-drug benchmark's ground truth needs:
    p.add_argument("--normalization", choices=("none", "logcp10k"), default="none",
                   help="Apply log1p(CP10K) to a raw-count panel .X (sparse, in place) before matching.")
    p.add_argument("--obs-from", default=None,
                   help="Optional h5ad whose obs columns (condition/batch/role labels) are copied onto the panel by "
                        "cell name; the panel is also restricted to that file's cells.")
    p.add_argument("--control-col", default=None,
                   help="Optional obs column selecting control cells (value 'True'/'control'); overrides --control-regex.")
    p.add_argument("--control-metadata", default=None,
                   help="Optional metadata CSV; control cells are those whose --control-metadata-id-col value has "
                        "--control-metadata-role-col == 'control' (the PBMC new-drug scripts' definition).")
    p.add_argument("--control-metadata-id-col", default="sample_id",
                   help="Metadata column holding the id that is matched against --control-metadata-obs-col.")
    p.add_argument("--control-metadata-obs-col", default=None,
                   help="Panel obs column the metadata ids refer to (default: --condition-col).")
    p.add_argument("--control-metadata-role-col", default="panel_role")
    p.add_argument("--source-conditions-col", default=None,
                   help="Column of --conditions-from listing ';'-separated panel conditions whose cells are pooled per output "
                        "condition (e.g. a held-out drug's several single-drug samples).")
    p.add_argument("--key-cols", default="prediction_role,combo_key",
                   help="Columns of --conditions-from copied into <output>.conditions.csv so other methods' rows can "
                        "be matched by key rather than by condition_id.")
    return p.parse_args()


def _conditions_table(path: Path, source_col: str | None) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "condition_id" not in df.columns:
        # observed_response.csv: first column is the (unnamed) row index
        ids = pd.read_csv(path, index_col=0).index.astype(str).tolist()
        df = pd.DataFrame({"condition_id": ids})
    df["condition_id"] = df["condition_id"].astype(str)
    if source_col is not None:
        if source_col not in df.columns:
            raise ValueError(f"--source-conditions-col {source_col!r} not in {path}")
        df["_sources"] = df[source_col].astype(str).str.split(";")
    else:
        df["_sources"] = df["condition_id"].apply(lambda c: [c])
    return df.drop_duplicates("condition_id").reset_index(drop=True)


def main() -> None:
    args = parse_args()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    conditions = _conditions_table(Path(args.conditions_from), args.source_conditions_col)
    loadings = pd.read_csv(args.loadings, index_col=0)
    scale = pd.read_csv(args.scale, index_col=0)["scale"]

    adata = ad.read_h5ad(args.panel_h5ad)
    adata.obs_names_make_unique()
    if args.obs_from:
        ref = ad.read_h5ad(args.obs_from, backed="r")
        ref_obs = ref.obs.copy()
        ref_obs.index = ref_obs.index.astype(str)
        keep = adata.obs_names.isin(ref_obs.index)
        adata = adata[keep].copy()
        ref_obs = ref_obs.loc[adata.obs_names]
        for col in ref_obs.columns:
            if col not in adata.obs.columns:
                adata.obs[col] = ref_obs[col].to_numpy()
        print(f"Restricted panel to {adata.n_obs} cells present in {args.obs_from}; copied obs columns")
    if args.normalization == "logcp10k":
        import scipy.sparse as sp
        from ping.fit import normalize_matrix
        x = adata.X if sp.issparse(adata.X) else sp.csr_matrix(adata.X)
        adata.X = normalize_matrix(x.tocsr(), "logcp10k", keep_sparse=True)
        print("Applied log1p(CP10K) normalization")
    obs = adata.obs
    cond = obs[args.condition_col].astype(str).to_numpy()
    if args.control_metadata:
        meta = pd.read_csv(args.control_metadata).fillna("")
        ctrl_ids = set(meta.loc[meta[args.control_metadata_role_col].astype(str) == "control",
                                args.control_metadata_id_col].astype(str))
        obs_col = args.control_metadata_obs_col or args.condition_col
        control_indices = np.where(obs[obs_col].astype(str).isin(ctrl_ids).to_numpy())[0]
        print(f"Control cells from metadata: {len(control_indices)} cells in {len(ctrl_ids)} control samples")
    elif args.control_col:
        flag = obs[args.control_col].astype(str).str.lower().to_numpy()
        control_indices = np.where(np.isin(flag, ["true", "1", "control"]))[0]
    else:
        control_indices = np.where(pd.Series(cond).str.match(args.control_regex).to_numpy())[0]
    if len(control_indices) == 0:
        raise ValueError("No control cells selected")

    condition_index = build_condition_index(obs, args.condition_col)
    control_lookup = build_control_lookup(obs, control_indices, args.batch_col, args.cell_type_col)

    rows = []
    kept = []
    for _, row in conditions.iterrows():
        missing = [src for src in row["_sources"] if src not in condition_index]
        for src in missing:
            print(f"  [warn] no cells for panel condition {src!r} (output {row['condition_id']!r})")
        cells = [condition_index[src] for src in row["_sources"] if src in condition_index]
        if not cells:
            print(f"  [warn] skipping {row['condition_id']!r}: no cells")
            continue
        pooled = {row["condition_id"]: np.sort(np.concatenate(cells))}
        resp, _ = expected_matched_response(
            adata, row["condition_id"], control_indices, args.condition_col, args.batch_col, args.cell_type_col,
            condition_index=pooled, control_lookup=control_lookup,
        )
        rows.append(resp)
        kept.append(row["condition_id"])

    gene_delta = pd.DataFrame(np.vstack(rows), index=kept, columns=adata.var_names.astype(str))
    # the same projection as every projected baseline's
    proj = project_response_to_programs(gene_delta, loadings, scale)
    proj.to_csv(out)
    key_cols = [c for c in args.key_cols.split(",") if c and c in conditions.columns]
    conditions.set_index("condition_id").loc[kept, key_cols].reset_index().to_csv(
        Path(str(out) + ".conditions.csv"), index=False
    )
    print(f"Wrote canonical observed: {proj.shape[0]} conditions x {proj.shape[1]} programs -> {out} (+ .conditions.csv)")


if __name__ == "__main__":
    main()
