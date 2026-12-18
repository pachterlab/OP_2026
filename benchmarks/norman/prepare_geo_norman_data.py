#!/usr/bin/env python3
"""Build a GEARS-standard ``perturb_processed.h5ad`` directly from the
primary GEO source (GSE133344) for Norman, Horlbeck, Replogle, Ge, Xu,
Jost, Gilbert & Weissman, "Exploring genetic interaction manifolds
constructed from rich single-cell phenotypes," Science 365(6455):786-793,
2019 (doi:10.1126/science.aax4438).

The two downstream releases of this dataset are each one step further
removed from the primary source and each carry their own defects, so the
benchmarks use this script's output and not either of them:

  * GEARS's official release (``gears_norman_download``): already reduced
    to a 5,045-gene HVG panel at the source, and its ``cell_type`` metadata
    is wrong (it names an unrelated lung adenocarcinoma line -- the true
    cell line, per the paper, is K562).
  * CIPHER's Zenodo release (``cipher_norman``): keeps the full 33,694-gene
    panel but is itself a downstream reprocessing (barcode identity is only
    ~46%-concordant against GEARS's release at nominally-shared barcodes,
    and its "lymphoblasts" cell-type label is not the precise term for
    K562).

This script builds directly from GEO's own ``filtered_matrix.mtx``/
``filtered_genes.tsv``/``filtered_barcodes.tsv``/``filtered_cell_identities.csv``
(the primary-source release), with gemgroup-aware barcode disambiguation
(``cell_identities.csv``'s own ``cell_barcode`` column already carries the
gemgroup suffix, e.g. ``TTGAACGAGACTCGGA-2``) and the correct cell line
label (K562, from the paper text, not either downstream release's label).

Guide-identity parsing: ``cell_identities.csv``'s ``guide_identity`` column
is always of the form ``"{G1}_{G2}__{G1}_{G2}"`` (the pair repeated), where
each of G1/G2 is either a target gene symbol or a non-targeting control
guide -- there are (at least) four distinct ones in the raw data
(``NegCtrl0``/``NegCtrl1``/``NegCtrl10``/``NegCtrl11``, all functionally
equivalent and always paired only with each other, never with a real gene;
all of them must be treated as control, see ``parse_guide_identity``'s
docstring). Converted to GEARS format:
  * both slots non-targeting          -> ``ctrl``
  * one non-targeting, one gene       -> ``{GENE}+ctrl``
  * two genes                         -> ``{sorted(GENE1, GENE2)}`` joined by ``+``
The same conceptual pair can appear with gene/control in either guide slot
(e.g. both ``BAK1_NegCtrl0`` and ``NegCtrl0_BAK1`` occur in the raw data) --
alphabetical sorting collapses these to one canonical condition string.
Note this means condition strings here don't always match
``gears_norman_download``'s gene order for the same pair (e.g. this script
emits ``BAK1+KLF1``, that release has ``KLF1+BAK1`` for the same biological
condition) -- confirmed by direct set comparison that 104/107 nominally
"missing" conditions were just this reordering, not real coverage gaps;
only 3 conditions (all involving ``RHOXF2BB``, a gene with pre-existing
GO-graph annotation quirks across every dataset variant in this repo) are
genuinely absent from one side.

QC: restricted to ``good_coverage == True`` cells (104,507/111,446 with a
confident guide call), the standard Perturb-seq confident-assignment flag
in this dataset's own metadata -- not an ad hoc filter invented here.

Usage:
  conda activate ping
  python benchmarks/norman/prepare_geo_norman_data.py
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from ping.fit import normalize_matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--geo-dir", default="data/geo_gse133344")
    parser.add_argument(
        "--gene2go-source",
        default="data/gears_norman_download/gene2go_all.pkl",
        help="Reused as-is -- keyed by perturbed-gene identity (GO terms), independent of the expression dataset.",
    )
    parser.add_argument("--output-data-root", default="data/geo_norman_gears")
    parser.add_argument("--dataset-name", default="norman")
    parser.add_argument("--cell-type-label", default="K562")
    parser.add_argument(
        "--hvg-top-n", type=int, default=0,
        help="If >0, restrict the output panel to the top-N highly variable genes "
             "(scanpy seurat_v3 flavor, computed on raw counts) UNION every "
             "perturbed gene (so every condition stays representable and the "
             "GEARS gene-holdout split is unaffected). Default 0 = keep the full "
             "panel (the canonical result). This is a deliberate, opt-in, "
             "method-specific preprocessing path for AttentionPert, whose "
             "O(N^2) dense gene-adjacency was designed/validated on ~5k-gene "
             "HVG panels (GEARS's own official Norman release is 5,045 genes) "
             "and OOMs an 8GB GPU on the full 33,694-gene panel -- run from raw "
             "so the HVG selection and renormalization are part of one "
             "reproducible pipeline, not a pre-filtered intermediate. Every "
             "other method is still scored on its own full panel; the "
             "comparison is condition-matched, with AttentionPert's narrower "
             "gene basis disclosed (same treatment as scFoundation-GEARS's own "
             "smaller vocabulary).",
    )
    return parser.parse_args()


def parse_guide_identity(guide_identity: str) -> str:
    """Non-targeting control guides are not just the literal string
    "NegCtrl0" -- the raw data has (at least) NegCtrl0/1/10/11, all
    functionally equivalent non-targeting guides, always paired only with
    each other (e.g. "NegCtrl10_NegCtrl0"), never with a real gene.
    Special-casing only "NegCtrl0" would mistake the other three for real
    gene targets and split 9,319 pure-control cells into 3 bogus single-gene
    conditions ("NegCtrl1+ctrl"/"NegCtrl10+ctrl"/"NegCtrl11+ctrl") instead
    of folding them into "ctrl"."""
    first_half = guide_identity.split("__")[0]
    g1, g2 = first_half.split("_")
    genes = [g for g in (g1, g2) if not g.startswith("NegCtrl")]
    if not genes:
        return "ctrl"
    if len(genes) == 1:
        return f"{genes[0]}+ctrl"
    return "+".join(sorted(genes))


def main() -> None:
    args = parse_args()
    geo_dir = Path(args.geo_dir)

    scfoundation_gears_dir = Path(__file__).resolve().parent.parent.parent / "external" / "scFoundation" / "GEARS"
    sys.path.insert(0, str(scfoundation_gears_dir))
    from gears.data_utils import get_DE_genes, get_dropout_non_zero_genes  # noqa: E402

    print("Loading GEO GSE133344 filtered matrix/genes/barcodes...")
    matrix = sio.mmread(geo_dir / "GSE133344_filtered_matrix.mtx.gz").tocsr()  # genes x cells
    genes = pd.read_csv(geo_dir / "GSE133344_filtered_genes.tsv.gz", sep="\t", header=None, names=["gene_id", "gene_name"])
    barcodes = pd.read_csv(geo_dir / "GSE133344_filtered_barcodes.tsv.gz", header=None, names=["barcode"])
    print(f"  matrix: {matrix.shape[0]} genes x {matrix.shape[1]} cells")
    assert matrix.shape[0] == len(genes)
    assert matrix.shape[1] == len(barcodes)

    print("Loading cell identities and joining on barcode...")
    cell_id = pd.read_csv(geo_dir / "GSE133344_filtered_cell_identities.csv.gz")
    cell_id = cell_id[cell_id["good_coverage"]].copy()
    print(f"  {len(cell_id)}/{matrix.shape[1]} cells pass good_coverage QC")

    barcode_to_col = {bc: i for i, bc in enumerate(barcodes["barcode"])}
    cell_id = cell_id[cell_id["cell_barcode"].isin(barcode_to_col)].copy()
    cols = cell_id["cell_barcode"].map(barcode_to_col).to_numpy()
    print(f"  {len(cell_id)} cells matched to matrix columns by gemgroup-aware barcode")

    condition = cell_id["guide_identity"].map(parse_guide_identity)
    n_control = int((condition == "ctrl").sum())
    print(f"  {n_control} control cells, {condition.nunique()} distinct conditions after normalization")

    X = matrix[:, cols].T.tocsr()  # cells x genes, in cell_id row order
    total_count = np.asarray(X.sum(axis=1)).ravel()

    new_adata = ad.AnnData(
        X=X.astype(np.float32),
        obs=pd.DataFrame(
            {
                "condition": condition.to_numpy(),
                "cell_type": args.cell_type_label,
                "total_count": total_count,
                "gemgroup": cell_id["gemgroup"].to_numpy(),
            },
            index=cell_id["cell_barcode"].to_numpy(),
        ),
        var=pd.DataFrame(
            {"gene_id": genes["gene_id"].to_numpy()},
            index=genes["gene_name"].to_numpy(),
        ),
    )
    new_adata.var_names_make_unique()
    new_adata.var["gene_name"] = new_adata.var.index.astype(str)
    new_adata.layers["counts"] = new_adata.X.copy()

    if args.hvg_top_n and args.hvg_top_n > 0:
        import scanpy as sc

        perturbed_genes = sorted(
            g
            for c in pd.unique(condition)
            for g in str(c).split("+")
            if g != "ctrl"
        )
        in_panel = [g for g in perturbed_genes if g in new_adata.var_names]
        missing = sorted(set(perturbed_genes) - set(in_panel))
        if missing:
            print(f"  [hvg] {len(missing)} perturbed genes absent from the raw panel "
                  f"(kept as-is, not addable): {missing[:10]}")
        sc.pp.highly_variable_genes(
            new_adata, n_top_genes=args.hvg_top_n, flavor="seurat_v3", layer="counts"
        )
        keep_mask = new_adata.var["highly_variable"].to_numpy().copy()
        keep_mask[new_adata.var_names.isin(in_panel)] = True
        n_hvg = int(new_adata.var["highly_variable"].sum())
        new_adata = new_adata[:, keep_mask].copy()
        new_adata.var.drop(
            columns=[c for c in ("highly_variable", "highly_variable_rank", "means",
                                 "variances", "variances_norm") if c in new_adata.var.columns],
            inplace=True,
        )
        print(f"  [hvg] restricted to {new_adata.n_vars} genes "
              f"(top-{args.hvg_top_n} HVG = {n_hvg}, union {len(in_panel)} perturbed "
              f"genes; {new_adata.n_vars - n_hvg} perturbed genes were outside the HVG set)")

    # GEARS's own PertData.load() applies no normalization of its own -- it
    # trains directly on whatever's in .X, and its official released
    # datasets ship log-normalized. X must therefore be log1p(CP10K), not
    # raw counts (layers["counts"] keeps the raw copy for CIPHER/PING's own
    # from-scratch normalization).
    new_adata.X = normalize_matrix(new_adata.X, "logcp10k", keep_sparse=True)

    print("Computing DE-gene annotations...")
    new_adata = get_DE_genes(new_adata, skip_calc_de=False)
    new_adata = get_dropout_non_zero_genes(new_adata)

    output_dataset_dir = Path(args.output_data_root) / args.dataset_name
    output_dataset_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dataset_dir / "perturb_processed.h5ad"
    new_adata.write_h5ad(out_path)
    print(f"Wrote {out_path} ({new_adata.shape[0]} cells x {new_adata.shape[1]} genes)")

    gene2go_dst = Path(args.output_data_root) / "gene2go.pkl"
    gene2go_src = Path(args.gene2go_source)
    if gene2go_src.exists():
        shutil.copyfile(gene2go_src, gene2go_dst)
        print(f"Copied {gene2go_src} -> {gene2go_dst}")
    else:
        print(f"[warn] {gene2go_src} not found -- PertData(...) will fail without a gene2go.pkl at {gene2go_dst}")


if __name__ == "__main__":
    main()
