#!/usr/bin/env python3
"""Build PING program-score AnnData objects from full D-SPIN PBMC releases.

The released PBMC h5ad files store sparse raw-count matrices too large to hold normalized in memory, so this
command runs PING's program discovery (the same rule as ``ping.fit.compute_gene_program_scores``) in a streaming
sparse path: per-gene CP10K moments over all cells give the gene weights (``ping.fit.gene_program_weights``),
a second pass accumulates every gene's cell-weighted logCP10K moments and keeps the weighted genes' expression of
every cell, on which the programs are fit (``ping.fit.fit_program_basis``; cell weights from
``ping.fit.program_fit_cell_weights``), and all cells are scored chunk by chunk
(``ping.fit.project_program_scores``).
"""

from __future__ import annotations

__import__("sys").path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "scripts"))

import argparse
import json
import os
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from sparse_utils import as_csr_float
from ping.fit import (
    column_weighted_sums,
    cp10k_gene_moments,
    fit_program_basis,
    gene_fit_scaling,
    gene_program_weights,
    mean_std_from_sums,
    normalize_matrix,
    program_fit_cell_weights,
    program_gene_min_cells,
    project_program_scores,
    refuse_to_overwrite_program_output,
    scaled_fit_block,
    write_gene_program_outputs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Sparse raw-count PBMC h5ad.")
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
    parser.add_argument("--condition-col", default="sample_id")
    parser.add_argument("--batch-col", default="batch")
    parser.add_argument("--cd3-col", default="CD3")
    parser.add_argument("--sample-batch-col", default="sample_batch")
    parser.add_argument("--condition-output-col", default="condition_id")
    parser.add_argument("--batch-output-col", default="batch_match")
    parser.add_argument("--normalization", choices=["logcp10k"], default="logcp10k")
    parser.add_argument("--n-programs", type=int, required=True)
    parser.add_argument("--nmf-restarts", type=int, required=True)
    parser.add_argument("--nmf-max-iter", type=int, default=500)
    parser.add_argument("--nmf-seed", type=int, default=0)
    parser.add_argument("--nmf-balance-cols", default="sample_id,cell_type_coarse")
    parser.add_argument("--chunk-rows", type=int, default=5000)
    parser.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("OMP_NUM_THREADS", "8")),
        help="Processes for the two streaming passes over all cells (gene statistics, projection); chunks are "
             "independent, so the result does not depend on this. Default: OMP_NUM_THREADS, else 8.",
    )
    parser.add_argument("--top-genes-per-program", type=int, default=25)
    return parser.parse_args()


_WORKER: dict = {}


def _init_worker(input_path: str, payload: dict) -> None:
    """Per-process state for map_chunks: the backed input (each worker opens its own HDF5 handle) and the
    arguments shared by every chunk."""
    _WORKER["backed"] = ad.read_h5ad(input_path, backed="r")
    _WORKER.update(payload)


def map_chunks(input_path: str, n_rows: int, chunk_rows: int, func, workers: int, payload: dict | None = None):
    """Yield func(start, end) for consecutive row chunks of the backed input, in chunk order. Chunks are
    independent, so workers > 1 farms them out to a process pool (spawned, each with its own file handle) with no
    change to any chunk's result; workers == 1 runs in this process."""
    bounds = [(start, min(start + chunk_rows, n_rows)) for start in range(0, n_rows, chunk_rows)]
    if workers <= 1:
        _init_worker(input_path, payload or {})
        for start, end in bounds:
            yield func(start, end)
        return
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_init_worker, initargs=(input_path, payload or {})) as pool:
        yield from pool.map(func, *zip(*bounds), chunksize=1)


def _gene_stats_chunk(start: int, end: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return cp10k_gene_moments(as_csr_float(_WORKER["backed"].X[start:end, :]))


def sparse_gene_moments(
    input_path: str, n_cells: int, n_genes: int, chunk_rows: int, workers: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``ping.fit.cp10k_gene_moments`` over all cells, streamed in row chunks."""
    expressed = np.zeros(n_genes, dtype=np.int64)
    total = np.zeros(n_genes, dtype=np.float64)
    total_square = np.zeros(n_genes, dtype=np.float64)
    # accumulated in chunk order whatever the worker count, so the sums are bit-identical
    for chunk_expressed, chunk_total, chunk_square in map_chunks(input_path, n_cells, chunk_rows,
                                                                 _gene_stats_chunk, workers):
        expressed += chunk_expressed
        total += chunk_total
        total_square += chunk_square
    return expressed, total, total_square


def make_unique(values: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for value in values:
        base = value if value else "feature"
        count = seen.get(base, 0)
        seen[base] = count + 1
        out.append(base if count == 0 else f"{base}.{count + 1}")
    return out


def feature_names(backed: ad.AnnData) -> list[str]:
    if "gene_name" in backed.var and len(backed.var["gene_name"]) == backed.n_vars:
        names = [str(value) for value in backed.var["gene_name"].to_numpy()]
    else:
        names = [str(value) for value in backed.var_names.astype(str)]
    return make_unique(names)


def _fit_chunk(start: int, end: int) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """One chunk of the fit pass: its cell-weighted logCP10K sums over every gene and the dense logCP10K block of
    the weighted genes."""
    logged = normalize_matrix(as_csr_float(_WORKER["backed"].X[start:end, :]), "logcp10k", keep_sparse=True)
    cell_weight = _WORKER["cell_weight"]
    sums = column_weighted_sums(logged, None if cell_weight is None else cell_weight[start:end])
    return (*sums, logged[:, _WORKER["genes"]].toarray())


def weighted_gene_fit_inputs(
    input_path: str, n_cells: int, genes: np.ndarray, cell_weight: np.ndarray | None, chunk_rows: int, workers: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Streamed over all cells: (every gene's cell-weighted logCP10K mean, its standard deviation, the cells x
    weighted-genes logCP10K block)."""
    block = np.empty((n_cells, len(genes)), dtype=np.float64)
    total_weight, total, total_square, start = 0.0, 0.0, 0.0, 0
    # accumulated in chunk order whatever the worker count, so the sums are bit-identical
    for chunk_weight, chunk_total, chunk_square, chunk_block in map_chunks(
            input_path, n_cells, chunk_rows, _fit_chunk, workers, {"genes": genes, "cell_weight": cell_weight}):
        total_weight += chunk_weight
        total = total + chunk_total
        total_square = total_square + chunk_square
        block[start:start + chunk_block.shape[0]] = chunk_block
        start += chunk_block.shape[0]
    return (*mean_std_from_sums(total_weight, total, total_square), block)


def _project_chunk(start: int, end: int) -> np.ndarray:
    scores = project_program_scores(normalize_matrix(as_csr_float(_WORKER["backed"].X[start:end, :]), "logcp10k", keep_sparse=True), _WORKER["basis"])
    if not np.all(np.isfinite(scores)):
        raise FloatingPointError("non-finite projected program scores")
    return scores.astype(np.float32, copy=False)


def add_output_metadata(obs: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    out = obs.copy()
    if args.sample_batch_col in out:
        out[args.condition_output_col] = out[args.sample_batch_col].astype(str).to_numpy()
    else:
        out[args.condition_output_col] = (
            out[args.condition_col].astype(str) + "_" + out[args.batch_col].astype(str)
        ).to_numpy()
    cd3_numeric = pd.to_numeric(out[args.cd3_col], errors="coerce").fillna(0.0)
    out["cd3_binary"] = np.where(cd3_numeric.to_numpy() > 0, "CD3pos", "CD3neg")
    out[args.batch_output_col] = out[args.batch_col].astype(str) + "_" + out["cd3_binary"].astype(str)
    out["if_control"] = out[args.condition_col].astype(str).str.startswith("CONTROL").to_numpy()
    return out


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    output_dir = Path(args.output_dir)
    # Fail fast, before any expensive computation, rather than only at the
    # final write -- write_gene_program_outputs (below) separately guards the
    # NMF basis itself via the same --rerun flag.
    refuse_to_overwrite_program_output(output_path, args.rerun, what="program-scores h5ad")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    backed = ad.read_h5ad(input_path, backed="r")
    obs = backed.obs.reset_index(drop=False).rename(columns={"index": "_obs_name"})
    obs["_source_row_index"] = np.arange(backed.n_obs)
    if args.condition_col not in obs:
        raise ValueError(f"condition column {args.condition_col!r} not found")
    if args.batch_col not in obs:
        raise ValueError(f"batch column {args.batch_col!r} not found")
    if args.cd3_col not in obs:
        raise ValueError(f"CD3 column {args.cd3_col!r} not found")

    stats_started = time.time()
    moments = sparse_gene_moments(str(input_path), backed.n_obs, backed.n_vars, args.chunk_rows, args.workers)
    weight, gene_table, weight_meta = gene_program_weights(*moments, backed.n_obs,
                                                          program_gene_min_cells(obs, args.nmf_balance_cols))
    names = feature_names(backed)
    stats_seconds = time.time() - stats_started
    print(
        json.dumps(
            {
                "stage": "gene_weights_complete",
                "weighted_genes": weight_meta["n_genes_weighted"],
                "eligible_genes": weight_meta["n_prevalent"],
                "seconds": round(stats_seconds, 3),
            }
        ),
        flush=True,
    )

    fit_started = time.time()
    cell_weight = program_fit_cell_weights(obs, args.nmf_balance_cols)
    mean, std, block = weighted_gene_fit_inputs(
        str(input_path), backed.n_obs, np.flatnonzero(weight > 0), cell_weight, args.chunk_rows, args.workers)
    genes, center, scale = gene_fit_scaling(mean, std, weight, gene_table["matched_deviation"].notna().to_numpy())
    basis = fit_program_basis(scaled_fit_block(block, center, scale, cell_weight), genes, center, scale,
                              args.n_programs, args.nmf_seed, args.nmf_max_iter, args.nmf_restarts)
    del block
    fit_seconds = time.time() - fit_started
    print(json.dumps({"stage": "program_fit_complete", "seconds": round(fit_seconds, 3)}), flush=True)

    program_cols = [f"P{i + 1:02d}" for i in range(args.n_programs)]
    write_gene_program_outputs(
        output_dir, basis, names, program_cols, args.top_genes_per_program, gene_table=gene_table,
        force=args.rerun,
    )

    scores = np.empty((backed.n_obs, args.n_programs), dtype=np.float32)
    projection_started = time.time()
    start = 0
    for block in map_chunks(str(input_path), backed.n_obs, args.chunk_rows, _project_chunk, args.workers,
                            {"basis": basis}):
        end = start + block.shape[0]
        scores[start:end, :] = block
        start = end
        if end % 100000 < args.chunk_rows or end == backed.n_obs:
            print(
                json.dumps(
                    {
                        "stage": "projection_progress",
                        "cells_projected": int(end),
                        "seconds": round(time.time() - projection_started, 3),
                    }
                ),
                flush=True,
            )

    score_obs = add_output_metadata(backed.obs.copy(), args)
    var = pd.DataFrame(index=program_cols)
    var["program"] = program_cols
    score_adata = ad.AnnData(X=scores, obs=score_obs, var=var)
    metadata = {
        "input": str(input_path),
        "output": str(output_path),
        "output_dir": str(output_dir),
        "n_cells": int(backed.n_obs),
        "n_conditions": int(score_obs[args.condition_output_col].nunique()),
        "n_source_sample_ids": int(score_obs[args.condition_col].astype(str).nunique()),
        "n_genes_initial": int(backed.n_vars),
        "normalization": args.normalization,
        "condition_output_col": args.condition_output_col,
        "batch_output_col": args.batch_output_col,
        **weight_meta,
        **basis.meta,
        "nmf_balance_cols": args.nmf_balance_cols,
        "workers": int(args.workers),
        "gene_weight_seconds": float(stats_seconds),
        "program_fit_seconds": float(fit_seconds),
        "projection_seconds": float(time.time() - projection_started),
        "total_seconds": float(time.time() - started),
    }
    score_adata.uns["ping_pbmc_full_program_score_metadata"] = metadata
    score_adata.write_h5ad(output_path)
    (output_dir / "program_score_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    backed.file.close()
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
