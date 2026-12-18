#!/usr/bin/env python3
"""Rank selection for PING gene programs.

Fits PING's gene programs (``ping.fit.fit_gene_programs_from_gram``) at every rank from 2 to ``--max-rank`` on one
fixed matrix -- the fit cells' centred, weighted expression, built exactly as program discovery builds it -- and
chooses the number of programs with ``select_program_rank``.

A program is a disjoint gene set, so k programs always explain at least what the k highest-energy genes do on their
own, and exactly that if genes vary independently. The *excess* is the explained energy above this reference: what
the programs explain because genes co-vary. It rises while added programs capture shared variation and falls once an
added program gains less than a single gene would. The selected rank is the smallest whose excess is within the
start-to-start standard deviation of the largest excess, i.e. the fewest programs that explain as much shared
variation as any number does, up to the optimiser's own scatter.

Per rank the output also reports the relative reconstruction error and the restart agreement (mean cosine between
the best start's programs and each other start's, after one-to-one matching). Writes ``rank_selection.json`` and a
three-panel figure to ``--output-dir``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from ping.fit import (
    cp10k_gene_moments,
    fit_gene_programs_from_gram,
    gene_program_weights,
    h5ad_matrix,
    normalize_matrix,
    program_fit_cell_weights,
    program_gene_min_cells,
    weighted_fit_matrix,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="Input h5ad file.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-rank", type=int, default=60, help="Ranks 2..max-rank are evaluated.")
    parser.add_argument("--input-layer", default="X", help="adata.X or a named adata.layers entry.")
    parser.add_argument(
        "--normalization",
        choices=("none", "pflog", "logcp10k"),
        default="none",
        help="Normalization applied to --input-layer ('logcp10k' is the project-wide default for raw counts).",
    )
    parser.add_argument(
        "--counts-layer",
        default=None,
        help="Raw-count layer for the gene weights ('X' for adata.X). Default: --input-layer when it is normalized "
             "here, else adata.layers['counts'].",
    )
    parser.add_argument("--nmf-restarts", type=int, default=100, help="Random starts per rank.")
    parser.add_argument("--nmf-max-iter", type=int, default=500)
    parser.add_argument("--nmf-seed", type=int, default=0)
    parser.add_argument("--nmf-balance-cols", default=None,
                        help="Comma-separated obs columns whose joint groups are balanced (1/sqrt(n) per cell).")
    parser.add_argument("--figure-format", choices=("pdf", "png", "svg"), default="pdf")
    parser.add_argument(
        "--max-threads",
        type=int,
        default=None,
        help="BLAS thread cap for the fits (default: os.cpu_count(), i.e. this process owns the machine). Set it "
             "whenever anything else is running on a shared box.",
    )
    return parser.parse_args()


def select_program_rank(ranks, energy_by_start, gene_energy_share) -> dict[str, Any]:
    """The number of programs, from every start's explained energy at every rank.

    ``energy_by_start`` is ranks x starts; ``gene_energy_share`` each weighted gene's share of the matrix's energy.
    The best explained energy at a rank is the largest over its starts and over every smaller rank (more programs
    can always reproduce fewer). Its excess over the summed shares of the ``rank`` highest-energy genes -- what that
    many programs explain when genes vary independently -- peaks at ``max_excess_rank``; the tolerance is the
    standard deviation over starts of the explained energy there. ``selected_rank`` is the smallest rank whose
    excess is within the tolerance of the peak. Returns those three and the per-rank ``explained_energy``,
    ``independent_genes_energy`` and ``excess`` arrays."""
    ranks = np.asarray(ranks, dtype=int)
    energy = np.asarray(energy_by_start, dtype=float)
    if energy.ndim != 2 or energy.shape[0] != len(ranks) or energy.shape[1] < 2:
        raise ValueError("energy_by_start must be ranks x starts with at least two starts")
    if np.any(np.diff(ranks) <= 0):
        raise ValueError("ranks must be strictly increasing")
    best = np.maximum.accumulate(energy.max(axis=1))
    reference = np.cumsum(np.sort(np.asarray(gene_energy_share, dtype=float))[::-1])[ranks - 1]
    excess = best - reference
    peak = int(np.argmax(excess))
    tolerance = float(energy[peak].std(ddof=1))
    selected = int(np.flatnonzero(excess >= excess[peak] - tolerance)[0])
    return {"selected_rank": int(ranks[selected]), "max_excess_rank": int(ranks[peak]), "tolerance": tolerance,
            "explained_energy": best, "independent_genes_energy": reference, "excess": excess}


def evaluate_ranks(G: np.ndarray, ranks: list[int], args: argparse.Namespace) -> tuple[np.ndarray, list[float]]:
    """Every start's explained energy (ranks x starts) and the restart agreement at each rank."""
    import threadpoolctl

    energy, agreement = [], []
    with threadpoolctl.threadpool_limits(limits=args.max_threads or os.cpu_count() or 1):
        for rank in ranks:
            _, meta = fit_gene_programs_from_gram(G, rank, args.nmf_seed, args.nmf_max_iter, args.nmf_restarts)
            energy.append(meta["explained_energy_by_restart"])
            agreement.append(float(meta["restart_agreement"]))
            print(f"  rank {rank}: explained={max(energy[-1]):.4f} agreement={agreement[-1]:.4f}", flush=True)
    return np.asarray(energy), agreement


def _plot(summary: dict[str, Any], out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = summary["ranks"]
    ranks = [r["rank"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].plot(ranks, [r["explained_energy"] for r in rows], color="steelblue", label="programs")
    axes[0].plot(ranks, [r["independent_genes_energy"] for r in rows], color="grey", label="independent genes")
    axes[0].set_ylabel("Explained energy")
    axes[0].legend()
    axes[1].plot(ranks, [r["excess"] for r in rows], color="seagreen")
    axes[1].set_ylabel("Excess over independent genes")
    axes[2].plot(ranks, [r["restart_agreement"] for r in rows], color="darkorange")
    axes[2].set_ylabel("Restart agreement (matched cosine)")
    for ax in axes:
        ax.axvline(summary["selected_rank"], ls="--", color="black", lw=1)
        ax.set_xlabel("Number of programs (rank)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.max_rank < 3:
        raise ValueError("--max-rank must be >= 3")
    if args.nmf_restarts < 2:
        raise ValueError("--nmf-restarts must be >= 2 (the tolerance and restart agreement compare starts)")
    ranks = list(range(2, args.max_rank + 1))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.input} ...", flush=True)
    try:
        import anndata as ad
    except ImportError as exc:
        raise RuntimeError("ping-nmf-rank requires the anndata package") from exc

    adata = ad.read_h5ad(args.input)
    matrix, _ = h5ad_matrix(adata, args.input_layer, densify=False)
    counts_layer = args.counts_layer or (args.input_layer if args.normalization != "none" else "counts")
    if counts_layer == "X":
        counts = adata.X
    elif counts_layer in adata.layers:
        counts = adata.layers[counts_layer]
    else:
        raise ValueError(f"raw-count layer {counts_layer!r} not found (needed for the gene weights)")
    weight, table, weight_meta = gene_program_weights(*cp10k_gene_moments(counts), adata.n_obs,
                                                     program_gene_min_cells(adata.obs, args.nmf_balance_cols))
    matrix = normalize_matrix(matrix, args.normalization, keep_sparse=True)
    Z, genes, _, _ = weighted_fit_matrix(
        matrix, weight, table["matched_deviation"].notna().to_numpy(),
        cell_weight=program_fit_cell_weights(adata.obs, args.nmf_balance_cols))
    n_cells = int(Z.shape[0])
    print(f"Fit matrix: {n_cells} cells x {Z.shape[1]} weighted genes "
          f"(of {weight_meta['n_prevalent']} scored)", flush=True)
    G = Z.T @ Z
    del Z, matrix, adata
    print(f"Ranks 2..{args.max_rank} | {args.nmf_restarts} starts each", flush=True)

    energy, agreement = evaluate_ranks(G, ranks, args)
    choice = select_program_rank(ranks, energy, np.diag(G) / np.trace(G))
    rows = [{"rank": rank,
             "explained_energy": round(float(choice["explained_energy"][i]), 6),
             "explained_energy_std": round(float(energy[i].std(ddof=1)), 6),
             "independent_genes_energy": round(float(choice["independent_genes_energy"][i]), 6),
             "excess": round(float(choice["excess"][i]), 6),
             "reconstruction_error": round(float(np.sqrt(max(1.0 - choice["explained_energy"][i], 0.0))), 6),
             "restart_agreement": round(agreement[i], 6)}
            for i, rank in enumerate(ranks)]
    summary: dict[str, Any] = {
        "selected_rank": choice["selected_rank"],
        "max_excess_rank": choice["max_excess_rank"],
        "tolerance": choice["tolerance"],
        "n_restarts": args.nmf_restarts,
        "n_cells_fit": n_cells,
        "n_genes_weighted": int(len(genes)),
        "gene_weights": weight_meta,
        "ranks": rows,
    }
    json_path = output_dir / "rank_selection.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n")
    fig_path = output_dir / f"rank_selection.{args.figure_format}"
    _plot(summary, fig_path)
    print(f"Selected rank: {choice['selected_rank']} (largest excess at {choice['max_excess_rank']})")
    print(f"Results: {json_path}")
    print(f"Figure:  {fig_path}")


if __name__ == "__main__":
    main()
