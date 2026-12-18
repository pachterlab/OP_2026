#!/usr/bin/env python3
"""Run a scGen prediction benchmark on the focused PBMC CD3 drug panel.

The benchmark mirrors the CPA runner but uses scGen latent arithmetic:
single-drug latent shifts are estimated from matched single-drug and control
cells, held-out pair cells are predicted by adding the two drug shifts to
matched control-cell latent states, and predictions are decoded back to the
program-score space before condition-level response scoring.

Thin wrapper: the actual model lives in benchmarks/helpers/drug_pair_scgen.py's
run_scgen_benchmark().
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "helpers"))
from drug_pair_scgen import run_scgen_benchmark


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="data/pbmc_drug_panel_cd3.h5ad",
        help="Cell-by-gene AnnData (raw gene-space input, scGen's native representation).",
    )
    parser.add_argument("--output-dir", default="pbmc_drug_panel_scgen_program_space_all_pairs")
    parser.add_argument("--condition-col", default="sample_id")
    parser.add_argument("--batch-col", default="batch")
    parser.add_argument("--cell-type-col", default="cell_type_coarse")
    parser.add_argument("--panel-role-col", default="panel_role")
    parser.add_argument("--drug-a-col", default="drug_a")
    parser.add_argument("--drug-b-col", default="drug_b")
    parser.add_argument("--category-a-col", default="drug_category_a")
    parser.add_argument("--category-b-col", default="drug_category_b")
    parser.add_argument("--max-pairs", type=int, default=0, help="For a quick test run, hold out only the first N pairs.")
    parser.add_argument(
        "--cells-per-condition",
        type=int,
        default=0,
        help="Optional per-sample cell cap before training. Zero keeps all cells.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-latent", type=int, default=32)
    parser.add_argument("--hidden-width", type=int, default=128)
    parser.add_argument("--hidden-layers", type=int, default=2)
    parser.add_argument("--dropout-rate", type=float, default=0.1)
    parser.add_argument(
        "--standardize-features",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Z-score program coordinates using train-split cells before scGen training. "
            "Condition-level response outputs are multiplied back to the original units."
        ),
    )
    parser.add_argument("--top-n", type=int, default=10)
    return parser.parse_args()


if __name__ == "__main__":
    run_scgen_benchmark(parse_args())
