#!/usr/bin/env python3
"""Build a GEARS-standard ``perturb_processed.h5ad`` (plus a scoped ``go.csv``)
directly from the primary GEO source (GSE146194) for Replogle, Norman, Xu,
Hussmann, Chen, Cogan, Meer, Terry, Riordan, Srinivas, Fiddes, Arthur,
Alvarado, Pfeiffer, Mikkelsen, Weissman & Adamson, "Combinatorial single-cell
CRISPR screens by direct guide RNA capture and targeted sequencing," Nature
Biotechnology 38:954-961, 2020 (doi:10.1038/s41587-020-0470-y).

GSE146194 bundles 11 samples across 5 sub-experiments; only one is a genuine
combinatorial genetic-interaction screen with both single- and double-gene
conditions -- **exp6** (GSM4367984), paired CRISPRi knockdown of
cholesterol-biosynthesis genes crossed against DNA-repair genes in K562,
across 6 gemgroups. The other sub-experiments are either platform-comparison
technical validation (UPR knockdown across 5 capture platforms, exp1-5) or
single-gene-only compact-library tests (CRISPRi/CRISPRa multiplexing,
exp7/8), and exp9/exp10 are lower-lane-count resequencing/target-enrichment
replicates of exp6 itself that ship only ``raw_cell_identities.csv``
(unfiltered guide calls) rather than the QC'd ``cell_identities.csv`` exp6
has. exp6 is therefore the closest structural analog to the existing Norman
(GSE133344) genetic-interaction benchmark -- singles + pairs, K562, same lab
QC conventions -- and is what this script builds from
(``benchmarks/norman/prepare_geo_norman_data.py`` is the sibling script for
Norman; this one is deliberately simpler because exp6's
``cell_identities.csv`` already carries clean per-row ``gene_A``/``gene_B``
gene-symbol columns, unlike Norman's packed ``guide_identity`` string).

Guide-identity parsing: each row's ``gene_A``/``gene_B`` columns are either a
target gene symbol or a non-targeting control identity of the form
``NegCtrl<N>`` (there are several distinct non-targeting tokens in the raw
data, e.g. ``NegCtrl1``, ``NegCtrl3``, ``NegCtrl02093`` -- all functionally
equivalent). Converted to GEARS format:
  * both slots non-targeting          -> ``ctrl``
  * one non-targeting, one gene       -> ``{GENE}+ctrl``
  * two genes                         -> ``{sorted(GENE1, GENE2)}`` joined by ``+``

Two genes (``FDPS``, ``HUS1``) are each represented by a second, independently
designed guide set under a distinct token (``FDPS_2``, ``HUS1_2``). These are
collapsed into the base gene symbol here (``FDPS_2`` -> ``FDPS``, ``HUS1_2``
-> ``HUS1``), treating both guide sets as replicates of the same biological
perturbation rather than as distinct conditions -- this was an explicit
scope decision (not something discoverable from the data alone), since the
two guide sets' phenotypic equivalence isn't independently verified but
treating them as one perturbation is the more natural read of the screen's
own design intent and keeps gene identity consistent with GO-kernel lookups
downstream (NCBI's gene2go has no literal "FDPS_2"/"HUS1_2" entry).

QC: restricted to ``good_coverage == True`` cells, the standard Perturb-seq
confident-assignment flag in this dataset's own metadata (same convention as
GSE133344) -- not an ad hoc filter invented here. In practice every one of
exp6's 37,238 cells already passes this flag; the filter is kept for
correctness/parity with the Norman script rather than because it changes
anything here.

go.csv: generated (not copied) from the existing genome-wide ``gene2go_all.pkl``
(already established as dataset-agnostic, identity-keyed by gene symbol --
see ``prepare_geo_norman_data.py``'s own reuse of it), scoped to this
dataset's own ~41-gene perturbed-gene panel via GEARS's own
``gears.utils.get_go_auto`` (Jaccard similarity over GO term sets, same
mechanism GEARS itself uses to build a custom-gene-panel GO network when its
default global essential-gene network isn't being used).

Usage:
  conda activate ping
  python benchmarks/gse146194/prepare_geo_gse146194_data.py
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

# Genes with an independently-designed second guide set in this library;
# collapsed onto the base symbol (see module docstring).
GENE_SYMBOL_ALIASES = {
    "FDPS_2": "FDPS",
    "HUS1_2": "HUS1",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--geo-dir", default="data/geo_gse146194")
    parser.add_argument("--sample-prefix", default="GSM4367984_exp6")
    parser.add_argument(
        "--gene2go-source",
        default="data/gears_norman_download/gene2go_all.pkl",
        help="Reused as-is -- keyed by perturbed-gene identity (GO terms), independent of the expression dataset.",
    )
    parser.add_argument("--output-data-root", default="data/geo_gse146194_gears")
    parser.add_argument("--dataset-name", default="gse146194")
    parser.add_argument("--cell-type-label", default="K562")
    return parser.parse_args()


def normalize_gene_symbol(gene: str) -> str | None:
    """Return the canonical gene symbol for a gene_A/gene_B cell, or None for
    a non-targeting control identity (``NegCtrl<N>``, any suffix)."""
    if not gene or gene.startswith("NegCtrl"):
        return None
    return GENE_SYMBOL_ALIASES.get(gene, gene)


def parse_condition(gene_a: str, gene_b: str) -> str:
    genes = sorted(
        {g for g in (normalize_gene_symbol(gene_a), normalize_gene_symbol(gene_b)) if g is not None}
    )
    if not genes:
        return "ctrl"
    if len(genes) == 1:
        return f"{genes[0]}+ctrl"
    return "+".join(genes)


def main() -> None:
    args = parse_args()
    geo_dir = Path(args.geo_dir)
    prefix = args.sample_prefix

    scfoundation_gears_dir = Path(__file__).resolve().parent.parent.parent / "external" / "scFoundation" / "GEARS"
    sys.path.insert(0, str(scfoundation_gears_dir))
    from gears.data_utils import get_DE_genes, get_dropout_non_zero_genes  # noqa: E402
    from gears.utils import get_go_auto  # noqa: E402

    print(f"Loading GEO GSE146194 ({prefix}) filtered matrix/genes/barcodes...")
    matrix = sio.mmread(geo_dir / f"{prefix}.matrix.mtx.gz").tocsr()  # genes x cells
    features = pd.read_csv(
        geo_dir / f"{prefix}.features.tsv.gz",
        sep="\t",
        header=None,
        names=["gene_id", "gene_name", "feature_type"],
    )
    barcodes = pd.read_csv(geo_dir / f"{prefix}.barcodes.tsv.gz", header=None, names=["barcode"])
    print(f"  matrix: {matrix.shape[0]} genes x {matrix.shape[1]} cells")
    assert matrix.shape[0] == len(features)
    assert matrix.shape[1] == len(barcodes)

    gene_expression_mask = (features["feature_type"] == "Gene Expression").to_numpy()
    n_dropped = int((~gene_expression_mask).sum())
    if n_dropped:
        print(f"  dropping {n_dropped} non-'Gene Expression' features (e.g. guide-capture features)")
    matrix = matrix[gene_expression_mask]
    features = features.loc[gene_expression_mask].reset_index(drop=True)
    print(f"  {matrix.shape[0]} gene-expression features retained")

    print("Loading cell identities and joining on barcode...")
    cell_id = pd.read_csv(geo_dir / f"{prefix}.cell_identities.csv.gz")
    cell_id = cell_id[cell_id["good_coverage"]].copy()
    print(f"  {len(cell_id)}/{matrix.shape[1]} cells pass good_coverage QC")

    barcode_to_col = {bc: i for i, bc in enumerate(barcodes["barcode"])}
    cell_id = cell_id[cell_id["cell_barcode"].isin(barcode_to_col)].copy()
    cols = cell_id["cell_barcode"].map(barcode_to_col).to_numpy()
    print(f"  {len(cell_id)} cells matched to matrix columns by gemgroup-suffixed barcode")

    condition = [
        parse_condition(a, b)
        for a, b in zip(cell_id["gene_A"].fillna(""), cell_id["gene_B"].fillna(""))
    ]
    condition = pd.Series(condition, index=cell_id.index)
    n_control = int((condition == "ctrl").sum())
    n_single = int(condition.apply(lambda c: c != "ctrl" and "+" in c and "ctrl" in c).sum())
    n_double = int(condition.apply(lambda c: c != "ctrl" and "ctrl" not in c).sum())
    print(
        f"  {n_control} control cells, {n_single} single-gene-condition cells, "
        f"{n_double} double-gene-condition cells, {condition.nunique()} distinct conditions after normalization"
    )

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
            {"gene_id": features["gene_id"].to_numpy()},
            index=features["gene_name"].to_numpy(),
        ),
    )
    new_adata.var_names_make_unique()
    new_adata.var["gene_name"] = new_adata.var.index.astype(str)
    new_adata.layers["counts"] = new_adata.X.copy()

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
        print(f"[warn] {gene2go_src} not found -- go.csv generation below will fail without it")

    perturbed_genes = sorted(
        {
            gene
            for entry in condition
            if entry != "ctrl"
            for gene in entry.split("+")
            if gene != "ctrl"
        }
    )
    print(f"Generating go.csv for {len(perturbed_genes)} perturbed genes...")
    get_go_auto(perturbed_genes, str(Path(args.output_data_root)), args.dataset_name)
    print(f"Wrote {output_dataset_dir / 'go.csv'}")


if __name__ == "__main__":
    main()
