#!/usr/bin/env python3
"""PING (EB) drug-pair prediction on the PBMC drug panel (pairs from single-drug effects only).

Each held-out pair is predicted as the plain sum of its two drugs' EB-shrunk
single-drug effects; no pair data is used in fitting.

Thin wrapper: the actual model lives in benchmarks/helpers/drug_pair_eb.py's
run_eb(); this wrapper holds only
CLI defaults.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "helpers"))
from drug_pair_eb import run_eb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="data/pbmc_drug_panel_ping_program_scores.h5ad",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--condition-col", default="sample_id")
    parser.add_argument("--batch-col", default="batch")
    parser.add_argument("--cell-type-col", default="cell_type_coarse")
    parser.add_argument("--panel-role-col", default="panel_role")
    parser.add_argument("--drug-a-col", default="drug_a")
    parser.add_argument("--drug-b-col", default="drug_b")
    parser.add_argument("--category-a-col", default="drug_category_a")
    parser.add_argument("--category-b-col", default="drug_category_b")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument(
        "--canonical-observed",
        required=True,
        help=(
            "Shared ground truth (conditions x programs): the expected matched-control "
            "responses written by benchmarks/helpers/build_unified_responses.py. The held-out "
            "pairs are scored against it."
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    run_eb(parse_args())
