#!/usr/bin/env python3
"""Build a scFoundation-compatible GEARS ``PertData`` directory for Norman.

scFoundation's gene context embeddings cover a fixed 19,264-gene vocabulary
(``external/scFoundation/model/OS_scRNA_gene_index.19264.tsv``), which does
not match the GEO-derived panel every other Norman baseline reads
(``data/geo_norman_gears/norman/perturb_processed.h5ad``, 33,694 genes,
built by ``prepare_geo_norman_data.py``).

What this script does:
  * Reads ``perturb_processed.h5ad`` as-is (same cells, same
    condition/cell_type/condition_name labels as every other Norman
    baseline).
  * Reorders ``layers['counts']`` (raw UMI counts) onto the 19,264-gene
    scFoundation vocabulary: panel genes outside the vocabulary are dropped
    and vocabulary genes absent from the panel are zero-padded (the padding
    scFoundation's own ``main_gene_selection`` is designed for).
  * Sets ``obs['total_count']`` = per-cell sum of the raw counts over the
    whole input panel.
  * Recomputes DE-gene annotations (``rank_genes_groups_cov_all`` and
    friends) on the new gene panel -- positions shift when columns are
    reordered, and zero-padded genes never rank as DE since they carry no
    signal.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-h5ad",
        default="data/geo_norman_gears/norman/perturb_processed.h5ad",
        help=(
            "The GEO GSE133344-derived dataset built by "
            "benchmarks/norman/prepare_geo_norman_data.py."
        ),
    )
    parser.add_argument(
        "--gene-index-tsv",
        default="external/scFoundation/model/OS_scRNA_gene_index.19264.tsv",
    )
    parser.add_argument(
        "--source-data-root",
        default="data/geo_norman_gears",
        help="Existing GEARS data root to copy gene2go.pkl / go.csv / similarity network files from.",
    )
    parser.add_argument("--output-data-root", default="data/geo_norman_gears_scfoundation")
    parser.add_argument("--dataset-name", default="norman")
    return parser.parse_args()


def main_gene_selection(X_df: pd.DataFrame, gene_list: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Zero-pad/reorder X_df's columns to exactly `gene_list`.

    Verbatim logic from external/scFoundation/model/get_embedding.py's
    main_gene_selection (that copy is the correct one -- the duplicate in
    model/load.py is missing an `import pandas as pd` and is dead code, not
    used by GEARS's own training path).
    """
    to_fill_columns = list(set(gene_list) - set(X_df.columns))
    padding_df = pd.DataFrame(
        np.zeros((X_df.shape[0], len(to_fill_columns))),
        columns=to_fill_columns,
        index=X_df.index,
    )
    X_df = pd.DataFrame(
        np.concatenate([df.values for df in [X_df, padding_df]], axis=1),
        index=X_df.index,
        columns=list(X_df.columns) + list(padding_df.columns),
    )
    X_df = X_df[gene_list]
    return X_df, to_fill_columns


def main() -> None:
    args = parse_args()

    scfoundation_gears_dir = Path(__file__).resolve().parent.parent.parent / "external" / "scFoundation" / "GEARS"
    if not scfoundation_gears_dir.exists():
        raise SystemExit(f"{scfoundation_gears_dir} not found -- vendor scFoundation first")
    sys.path.insert(0, str(scfoundation_gears_dir))
    from gears.data_utils import get_DE_genes, get_dropout_non_zero_genes  # noqa: E402

    print(f"Loading {args.input_h5ad}")
    adata = ad.read_h5ad(args.input_h5ad)
    print(f"  {adata.shape[0]} cells, {adata.shape[1]} genes, {adata.obs['condition'].nunique()} conditions")

    counts = adata.layers["counts"]
    if sp.issparse(counts):
        counts = counts.toarray()
    counts = np.asarray(counts)
    total_count = counts.sum(axis=1)

    gene_list_df = pd.read_csv(args.gene_index_tsv, header=0, delimiter="\t")
    gene_list = list(gene_list_df["gene_name"])
    print(f"Remapping to {len(gene_list)}-gene scFoundation vocabulary")

    counts_df = pd.DataFrame(counts, index=adata.obs_names, columns=adata.var["gene_name"].astype(str))
    remapped_df, filled_columns = main_gene_selection(counts_df, gene_list)
    print(
        f"  {len(filled_columns)}/{len(gene_list)} genes zero-padded "
        f"(only {adata.shape[1]} genes measured in this panel)"
    )

    new_adata = ad.AnnData(
        X=sp.csr_matrix(remapped_df.values.astype(np.float32)),
        obs=adata.obs.copy(),
        var=pd.DataFrame(index=remapped_df.columns),
    )
    new_adata.var["gene_name"] = new_adata.var.index.astype(str)
    new_adata.obs["total_count"] = total_count

    print("Recomputing DE-gene annotations on the new gene panel...")
    new_adata = get_DE_genes(new_adata, skip_calc_de=False)
    new_adata = get_dropout_non_zero_genes(new_adata)

    output_dataset_dir = Path(args.output_data_root) / args.dataset_name
    output_dataset_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dataset_dir / "perturb_processed.h5ad"
    new_adata.write_h5ad(out_path)
    print(f"Wrote {out_path} ({new_adata.shape[0]} cells x {new_adata.shape[1]} genes)")

    source_root = Path(args.source_data_root)
    output_root = Path(args.output_data_root)
    gene2go_dst = output_root / "gene2go.pkl"
    gene2go_candidates = [source_root / "gene2go_all.pkl", source_root / "gene2go.pkl"]
    gene2go_src = next((p for p in gene2go_candidates if p.exists()), None)
    if gene2go_src is not None:
        shutil.copyfile(gene2go_src, gene2go_dst)
        print(f"Copied {gene2go_src} -> {gene2go_dst}")
    else:
        print(f"[warn] none of {gene2go_candidates} found -- PertData(...) will fail without a gene2go.pkl at {gene2go_dst}")

    # Only go.csv is safe to reuse: GEARS/gears/utils.py's
    # get_coexpression_network_from_train() caches by
    # "{split}_{seed}_{train_gene_set_size}_{threshold}_{k}_co_expression_network.csv"
    # -- NOT keyed by gene panel -- so reusing a co-expression network cached
    # for the source panel would silently apply it to the 19,264-gene
    # data. go.csv (get_go_auto) is keyed by perturbed-gene
    # identity (pert_names), which is unchanged, so it's safe to reuse.
    source_dataset_dir = source_root / args.dataset_name
    for src_file in source_dataset_dir.glob("go.csv"):
        dst_file = output_dataset_dir / src_file.name
        shutil.copyfile(src_file, dst_file)
        print(f"Copied {src_file} -> {dst_file}")


if __name__ == "__main__":
    main()
