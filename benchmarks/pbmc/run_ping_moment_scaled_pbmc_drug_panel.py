#!/usr/bin/env python3
"""Run strict zero-shot moment-scaled PING additivity on the PBMC drug panel.

The model trains only from controls and single-drug responses. Plain additivity
uses δ_A + δ_B for a held-out pair. Moment-scaled additivity estimates a single
global scale from the geometry of the single-drug response vectors:

    scale^2 = 2 E_d ||δ_d||^2 / E_{a<b} ||δ_a + δ_b||^2.

If single-drug response vectors have a shared positive component, naive pair
sums have inflated norms relative to independent additive draws. This
method-of-moments scale removes that inflation without using any pair outcomes.

Thin wrapper: the actual model lives in benchmarks/helpers/drug_pair_moment.py's
run_moment().
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "helpers"))
from drug_pair_moment import run_moment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="data/pbmc_drug_panel_ping_program_scores.h5ad",
        help="Cell-by-program AnnData with panel metadata.",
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
    run_moment(parse_args(), model_name="ping_moment_scaled_additive_all_pairs_heldout")
