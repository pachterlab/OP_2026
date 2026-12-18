"""Annotate a fitted program basis with curated gene sets (``ping-annotate``).

For each program of ``gene_program_loadings.csv`` (written by ``ping-fit --write-program-scores`` or the
program-discovery scripts), the top ``--n-top`` genes are tested for over-representation of each gene set in one or
more GMT collections (e.g. MSigDB Hallmark, GO:BP) against the background of all genes the programs were fit on
(`ping.interpretability.annotate_programs`). Genes are ranked by ``--ranking specificity`` (default; a gene's z-scored
loading across programs) or ``--ranking loading`` (the raw loading, dominated by highly expressed genes).

Writes to ``--output-dir``:

* ``program_enrichment_<ranking>.csv`` -- every program x term with q < ``--report-q``;
* ``program_annotations_<ranking>.csv`` -- one row per program: best term of each collection, its q-value and
  overlap, the number of significant terms, the top genes and a ``label``;
* ``summary_<ranking>.json``.

Example::

    ping-annotate --loadings results/my_fit/gene_program_loadings.csv \\
        --gmt hallmark=h.all.v2024.1.Hs.symbols.gmt --gmt gobp=c5.go.bp.v2024.1.Hs.symbols.gmt \\
        --output-dir results/my_fit/program_annotation
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ping.interpretability import annotate_programs, read_gmt


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--loadings", required=True, help="gene_program_loadings.csv (programs x genes).")
    parser.add_argument("--gmt", action="append", required=True, metavar="NAME=PATH",
                        help="Gene-set collection in GMT format, e.g. hallmark=h.all.v2024.1.Hs.symbols.gmt. "
                             "Repeatable; the first collection with a significant term gives each program's label.")
    parser.add_argument("--ranking", choices=["loading", "specificity"], default="specificity")
    parser.add_argument("--n-top", type=int, default=100, help="Top-ranked genes tested per program.")
    parser.add_argument("--min-size", type=int, default=10, help="Smallest gene set tested (after restriction to the basis genes).")
    parser.add_argument("--max-size", type=int, default=500, help="Largest gene set tested.")
    parser.add_argument("--report-q", type=float, default=0.05, help="BH q-value threshold for reporting a term.")
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    loadings = pd.read_csv(args.loadings, index_col=0)
    collections = {}
    for spec in args.gmt:
        if "=" not in spec:
            raise ValueError(f"--gmt expects NAME=PATH, got {spec!r}")
        name, path = spec.split("=", 1)
        collections[name] = read_gmt(path)

    enrichment, annotations = annotate_programs(
        loadings, collections, args.ranking, args.n_top, args.min_size, args.max_size, args.report_q
    )
    enrichment.to_csv(out_dir / f"program_enrichment_{args.ranking}.csv", index=False)
    annotations.to_csv(out_dir / f"program_annotations_{args.ranking}.csv", index=False)
    summary = {
        "loadings": args.loadings,
        "gmt": args.gmt,
        "ranking": args.ranking,
        "n_top": args.n_top,
        "n_programs": len(annotations),
        "n_background_genes": int(loadings.shape[1]),
        "n_programs_annotated": int((annotations["label"] != "").sum()),
        **{f"n_programs_with_{name}_hit": int((annotations[f"{name}_term"] != "").sum()) for name in collections},
    }
    (out_dir / f"summary_{args.ranking}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
