#!/usr/bin/env python3
"""Adapt geo_norman_gears into the schema SAMS-VAE's own
BaseNormanDataModule expects, instead of its own independent S3 copy of
Norman (a different preprocessing of the same underlying experiment; every
Norman baseline reads geo_norman_gears so that all are trained and scored on
one cell population).

SAMS-VAE's own data_module.py (sams_vae/data/norman/data_module.py) needs:
  - adata.layers['counts']: raw integer counts (already present in
    geo_norman_gears; SAMS-VAE moves this into .X itself and deletes
    .layers, so this script leaves .layers alone and just ensures 'counts'
    is there).
  - adata.obs['guide_<GENE>'] one-hot columns (get_guide_one_hot_cols keys
    off the literal substring "guide_") -- built here directly from the
    already-fitted PING Norman design matrix
    (results/norman_ping_geo_logcp10k/seed1/perturbation_design.csv,
    condition x ~101 design genes, 0/1) rather than re-deriving the design
    gene list from scratch, so the gene identity/ordering matches what PING
    itself uses.
  - adata.obs['guide_identity']: an arbitrary-but-consistent string label
    per condition (SAMS-VAE only ever compares it for combo detection via
    num_guides==2, imposing no format requirement of its own) -- reused
    directly as geo_norman_gears's own 'condition' column (e.g. 'AHR+FEV',
    'AHR+ctrl', 'ctrl'), since we also control the split-injection logic
    that reads it and can match on this exact format.

Gene panel: restricted to highly variable genes, as in the SAMS-VAE paper.
On a full transcriptome panel this is a numerical necessity for the
architecture, not a compute-budget choice: SAMS-VAE's basal_encoder_
input_normalization="log_standardize" path (batch_log_std, no epsilon/
variance floor) computes variance WITHIN the random training SPLIT, not the
full dataset, and 21,393/33,694 genes are expressed in under 1% of cells,
so a gene with nonzero full-dataset variance can still land at exactly zero
variance within a ~50%-of-combinations training subset by chance, giving
NaN at the first forward pass (dropping the 8,758 genes with zero
full-dataset variance is not enough). Selects the top `--n-hvg` genes by
scanpy's dispersion-based highly_variable_genes on log1p(CP10K)-normalized
data (computed once on the full dataset, so it doesn't vary by split/seed),
and always keeps every PING design gene regardless of its HVG rank (as
run_cipher_norman_forward.py always keeps single-KO target genes regardless
of expression level), since a design gene must survive for the guide_<GENE>
perturbation-effect columns to mean anything.

SAMS-VAE is therefore evaluated on a materially smaller gene panel
(~2,000-gene HVG panel) than every other Norman baseline, and its numbers
are reported in that restricted gene space.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--adata", default="data/geo_norman_gears/norman/perturb_processed.h5ad")
    p.add_argument(
        "--design-csv", required=True,
        help="PING's own condition x design-gene one-hot matrix -- reused for gene identity/ordering "
             "consistency rather than re-deriving the design gene list independently.",
    )
    p.add_argument("--condition-col", default="condition")
    p.add_argument("--n-hvg", type=int, default=2000,
                   help="Number of highly-variable genes to keep (scanpy default-scale choice, "
                        "matching common single-cell VAE literature convention). Design genes are "
                        "always force-kept on top of this regardless of HVG rank.")
    p.add_argument("--output", default="data/samsvae_norman_gears/norman.h5ad")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.adata} ...")
    adata = sc.read_h5ad(args.adata)
    if "counts" not in adata.layers:
        raise ValueError("geo_norman_gears is expected to carry adata.layers['counts'] (raw integer counts).")
    print(f"  {adata.n_obs} cells x {adata.n_vars} genes")

    print(f"Loading design matrix {args.design_csv} ...")
    design = pd.read_csv(args.design_csv, index_col=0)
    design_genes = list(design.columns)
    print(f"  {len(design_genes)} design genes: {design_genes[:5]}...")

    # HVG selection on log1p(CP10K)-normalized data (a separate, temporary
    # copy -- SAMS-VAE's own model wants raw counts in .X, computed below).
    # See the module docstring: this is a real numerical necessity for
    # SAMS-VAE's log_standardize encoder input, not a compute-budget choice.
    norm = adata.copy()
    sc.pp.normalize_total(norm, target_sum=1e4)
    sc.pp.log1p(norm)
    sc.pp.highly_variable_genes(norm, n_top_genes=args.n_hvg)
    hvg_mask = norm.var["highly_variable"].to_numpy()
    design_gene_mask = adata.var["gene_name"].isin(design_genes).to_numpy() if "gene_name" in adata.var else np.isin(adata.var_names.astype(str), design_genes)
    keep_mask = hvg_mask | design_gene_mask
    n_forced = int((design_gene_mask & ~hvg_mask).sum())
    print(f"  HVG selection: {int(hvg_mask.sum())} HVGs + {n_forced} force-kept design genes "
          f"outside the HVG set = {int(keep_mask.sum())} genes total")
    adata = adata[:, keep_mask].copy()

    # Defensive zero-variance check: HVG selection alone shouldn't select a
    # zero-variance gene, but a force-kept design gene could still be
    # pathologically flat.
    counts = adata.layers["counts"]
    if hasattr(counts, "toarray"):
        mean = np.asarray(counts.mean(axis=0)).ravel()
        mean_sq = np.asarray(counts.multiply(counts).mean(axis=0)).ravel()
    else:
        counts_dense = np.asarray(counts)
        mean = counts_dense.mean(axis=0)
        mean_sq = (counts_dense**2).mean(axis=0)
    variance = mean_sq - mean**2
    zero_var_mask = variance <= 0
    n_zero_var = int(zero_var_mask.sum())
    if n_zero_var > 0:
        print(f"  Dropping {n_zero_var}/{adata.n_vars} genes with exactly zero full-dataset variance "
              f"(should be rare after HVG selection; likely force-kept design genes)")
        adata = adata[:, ~zero_var_mask].copy()
    print(f"  Final panel: {adata.n_obs} cells x {adata.n_vars} genes")

    conditions = adata.obs[args.condition_col].astype(str)
    missing = sorted(set(conditions.unique()) - set(design.index))
    if missing:
        # A handful of Norman conditions involve genes outside PING's own
        # ~103-gene design set (e.g. IER5L, KIAA1804 -- the same genes
        # AttentionPert's own GO-graph construction separately flagged as
        # needing self-edges, so this looks like a genuine gap in this
        # dataset's design-gene annotation, not something specific to this
        # script). Dropped transparently rather than erroring, matching
        # this project's established pattern for a real, small, explainable
        # coverage gap (cf. Scouter's embedding-coverage-drop handling).
        n_before = adata.n_obs
        keep_mask = ~conditions.isin(missing).to_numpy()
        adata = adata[keep_mask].copy()
        conditions = adata.obs[args.condition_col].astype(str)
        print(f"  Dropping {n_before - adata.n_obs} cells across {len(missing)} conditions "
              f"outside PING's design gene set: {missing}")

    # Broadcast condition-level design rows to per-cell guide_<GENE> columns.
    design_aligned = design.loc[conditions.to_numpy()].to_numpy(dtype=np.float32)
    guide_cols = [f"guide_{gene}" for gene in design_genes]
    guide_df = pd.DataFrame(design_aligned, columns=guide_cols, index=adata.obs.index)
    for col in guide_cols:
        adata.obs[col] = guide_df[col].to_numpy()

    adata.obs["guide_identity"] = conditions.to_numpy()

    n_guides_per_cell = design_aligned.sum(axis=1)
    print(f"  guide count distribution: {pd.Series(n_guides_per_cell).value_counts().to_dict()}")
    non_integer = n_guides_per_cell[~np.isclose(n_guides_per_cell, np.round(n_guides_per_cell))]
    if non_integer.size > 0:
        raise ValueError(f"Non-integer guide counts found ({non_integer[:5]}) -- design matrix values are not strictly 0/1.")

    # sams_vae's BaseNormanDataModule does `self.adata.X = self.adata.layers["counts"]; del self.adata.layers`
    # itself -- leave .X and .layers untouched here, it only needs 'counts' present, which it already is.

    print(f"Writing {output_path} ...")
    adata.write_h5ad(output_path)
    print("Done.")


if __name__ == "__main__":
    main()
