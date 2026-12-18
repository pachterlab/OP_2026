#!/usr/bin/env python3
"""Write a standard result directory (observed_response.csv, predicted_response.csv) from one variant of another
run's response files, optionally restricted to one split's conditions.

``run_norman_additive_baseline.py`` writes several baselines into one directory (e.g. the all-singles variant as
``*_response_additive_all_singles.csv``); the projection step (``project_gene_response_to_programs.py``) reads a
directory holding plain ``observed_response.csv`` / ``predicted_response.csv``. This script bridges the two:

* ``--suffix _additive_all_singles`` selects the variant's files;
* ``--condition-summary`` with ``--split`` / ``--n-perturbed-genes`` keeps only those conditions, in that file's order,
  and writes ``prediction_conditions.csv`` (e.g. the K562 CRISPRa test pairs scored in the all-pairs comparison);
* ``--copy-summary`` carries the source's ``summary.json`` (its wall-clock) forward to the projection.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--suffix", default="", help="Variant suffix of the source files, e.g. _additive_all_singles.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--condition-summary", default=None,
                        help="condition_summary.csv (condition, split, n_perturbed_genes) to select rows from.")
    parser.add_argument("--split", default=None, help="Keep conditions in this split (e.g. test).")
    parser.add_argument("--n-perturbed-genes", type=int, default=None, help="Keep conditions with this many genes.")
    parser.add_argument("--copy-summary", action="store_true", help="Copy the source's summary.json.")
    args = parser.parse_args()

    src, out = Path(args.source_dir), Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    keep = None
    if args.condition_summary:
        cs = pd.read_csv(args.condition_summary)
        if args.split is not None:
            cs = cs[cs["split"] == args.split]
        if args.n_perturbed_genes is not None:
            cs = cs[cs["n_perturbed_genes"] == args.n_perturbed_genes]
        keep = cs["condition"].astype(str).tolist()
    for kind in ("observed", "predicted"):
        source = src / f"{kind}_response{args.suffix}.csv"
        if keep is None:
            shutil.copyfile(source, out / f"{kind}_response.csv")
        else:
            pd.read_csv(source, index_col=0).loc[keep].to_csv(out / f"{kind}_response.csv")
    if keep is not None:
        pd.DataFrame({"condition_id": keep}).to_csv(out / "prediction_conditions.csv", index=False)
    if args.copy_summary:
        shutil.copyfile(src / "summary.json", out / "summary.json")
    print(f"wrote {out} ({'all' if keep is None else len(keep)} conditions)")


if __name__ == "__main__":
    main()
