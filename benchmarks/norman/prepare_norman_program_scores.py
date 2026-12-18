#!/usr/bin/env python3
"""Build a K562 (Norman or GSE146194) cell-by-program AnnData with PING's program discovery
(`ping.fit.compute_gene_program_scores`, the same rule for every dataset): every gene detected in at least as many
cells as the median condition-by-cell-type group holds (`ping.fit.program_gene_min_cells`) is weighted by its
variance above that of a typical gene at its expression level
(`ping.fit.gene_program_weights`, from `adata.layers['counts']` over all cells, no condition labels), and disjoint
non-negative programs are fit on the centred, weighted expression of every cell,
the cells weighted to balance the condition-by-cell-type groups (`ping.fit.program_fit_cell_weights`).

Input is the GEO-sourced dataset (`prepare_geo_norman_data.py`, 33,694 genes), not GEARS's own 5,045-gene
`gears_norman_download` release. `--normalization logcp10k` (the reported choice) and `pflog` (the comparison
basis) are computed from `adata.layers['counts']`; `none` uses `--input-layer` as is.
"""

from __future__ import annotations

__import__("sys").path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "scripts"))

import argparse
import json
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp


from ping.fit import (
    compute_gene_program_scores,
    normalize_matrix,
    refuse_to_overwrite_program_output,
    write_gene_program_outputs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Norman h5ad (log-normalized X).")
    parser.add_argument("--output", required=True, help="Output cell-by-program h5ad.")
    parser.add_argument("--output-dir", required=True, help="Directory for program outputs and metadata.")
    parser.add_argument(
        "--rerun",
        action="store_true",
        help=(
            "Allow overwriting an existing program basis (--output-dir) or program-scores h5ad (--output). "
            "Refused by default: results already scored against the existing basis would silently stop matching "
            "it. Prefer a new, version-bumped --output/--output-dir over passing this."
        ),
    )
    parser.add_argument("--condition-col", default="condition")
    parser.add_argument("--input-layer", default="X")
    parser.add_argument(
        "--normalization",
        choices=("none", "pflog", "logcp10k"),
        default="none",
        help=(
            "'none' uses --input-layer as-is (default; matches GEARS's own log-normalized X). "
            "'logcp10k' applies log1p(CP10K) to adata.layers['counts'], matching "
            "run_gears_norman_ping.py's --normalization logcp10k convention (the "
            "log1p-everywhere default used project-wide). "
            "'pflog' applies PFlog (shifted-CLR) via scclr to adata.layers['counts'] instead, "
            "matching run_gears_norman_ping.py's --normalization pflog convention "
            "-- retained for backward comparison only."
        ),
    )
    parser.add_argument("--n-programs", type=int, required=True)
    parser.add_argument("--nmf-restarts", type=int, required=True)
    parser.add_argument("--nmf-max-iter", type=int, default=500)
    parser.add_argument("--nmf-seed", type=int, default=0)
    parser.add_argument("--nmf-balance-cols", default="condition,cell_type")
    parser.add_argument("--top-genes-per-program", type=int, default=25)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = Path(args.output)
    output_dir = Path(args.output_dir)
    # Fail fast, before any expensive computation; write_gene_program_outputs guards the basis itself.
    refuse_to_overwrite_program_output(output_path, args.rerun, what="program-scores h5ad")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    adata = ad.read_h5ad(args.input)
    if args.condition_col not in adata.obs:
        raise ValueError(f"condition column {args.condition_col!r} not found in adata.obs")
    if "counts" not in adata.layers:
        raise ValueError("program discovery requires adata.layers['counts'] (raw integer counts).")
    counts = sp.csr_matrix(adata.layers["counts"])

    if args.normalization == "pflog":
        print(f"Applying pflog (scclr) normalization to raw counts ({counts.shape}) ...", flush=True)
        matrix = normalize_matrix(counts, "pflog")
    elif args.normalization == "logcp10k":
        matrix = normalize_matrix(counts.astype(np.float64), "logcp10k", keep_sparse=True)
    else:
        matrix = adata.X if args.input_layer == "X" else adata.layers[args.input_layer]
        matrix = sp.csr_matrix(matrix, dtype=np.float64) if sp.issparse(matrix) else np.asarray(matrix, dtype=float)

    gene_names = adata.var_names.astype(str).tolist()
    scores, basis, gene_table = compute_gene_program_scores(matrix, counts, adata.obs, args)
    program_cols = [f"P{i + 1:03d}" for i in range(args.n_programs)]
    write_gene_program_outputs(
        output_dir, basis, gene_names, program_cols, args.top_genes_per_program, gene_table=gene_table,
        force=args.rerun,
    )

    score_obs = adata.obs.copy()
    var = pd.DataFrame(index=program_cols)
    var["program"] = program_cols
    score_adata = ad.AnnData(X=scores.astype(np.float32), obs=score_obs, var=var)

    metadata = {
        "input": str(args.input),
        "output": str(args.output),
        "output_dir": str(args.output_dir),
        "normalization": args.normalization,
        "n_cells": int(adata.n_obs),
        "n_conditions": int(score_obs[args.condition_col].astype(str).nunique()),
        "n_genes_initial": int(adata.n_vars),
        **basis.meta,
        "total_seconds": float(time.time() - started),
    }
    score_adata.uns["ping_norman_program_score_metadata"] = metadata
    score_adata.write_h5ad(output_path)
    (output_dir / "program_score_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
