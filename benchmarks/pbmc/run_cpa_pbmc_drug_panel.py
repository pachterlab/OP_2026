#!/usr/bin/env python3
"""Run a CPA prediction benchmark on the focused PBMC CD3 drug panel.

This runner is intentionally response-space apples-to-apples with PING: it
uses the saved cell-by-program AnnData as CPA's input, holds out drug-pair cells
from CPA training, predicts held-out pair program scores from matched control
cells, and scores condition-level response vectors in the same 30-dimensional
program basis.

Thin wrapper: the actual model lives in benchmarks/helpers/drug_pair_cpa.py's
run_cpa_benchmark().
Also re-exports several names (CONTROL_PERTURBATION, sanitize_drug, dense,
etc.) that many other PBMC scripts import from this module by name --
keep this import list in sync with theirs if it ever needs to shrink.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "helpers"))
from drug_pair_cpa import (
    CONTROL_PERTURBATION,
    choose_condition_cells,
    cell_matched_response,
    dense,
    matched_control_indices,
    metrics_frame,
    run_cpa_benchmark,
    sanitize_drug,
    summarize_metrics,
    top_residual_programs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="data/pbmc_drug_panel_cd3.h5ad",
        help="Cell-by-gene AnnData (raw gene-space input, CPA's native representation).",
    )
    parser.add_argument("--output-dir", default="pbmc_drug_panel_cpa_program_space_all_pairs")
    parser.add_argument("--condition-col", default="sample_id")
    parser.add_argument("--batch-col", default="batch")
    parser.add_argument("--cell-type-col", default="cell_type_coarse")
    parser.add_argument("--panel-role-col", default="panel_role")
    parser.add_argument("--drug-a-col", default="drug_a")
    parser.add_argument("--drug-b-col", default="drug_b")
    parser.add_argument("--category-a-col", default="drug_category_a")
    parser.add_argument("--category-b-col", default="drug_category_b")
    parser.add_argument("--if-control-col", default="if_control")
    parser.add_argument("--max-pairs", type=int, default=0, help="For a quick test run, hold out only the first N pairs.")
    parser.add_argument(
        "--cells-per-condition",
        type=int,
        default=0,
        help="Optional per-sample cell cap before training. Zero keeps all cells.",
    )
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-latent", type=int, default=32)
    parser.add_argument("--hidden-width", type=int, default=128)
    parser.add_argument("--hidden-layers", type=int, default=2)
    parser.add_argument("--doser-hidden-width", type=int, default=64)
    parser.add_argument(
        "--standardize-features",
        action="store_true",
        help=(
            "Z-score program coordinates using train-split cells before CPA training. "
            "Condition-level response outputs are multiplied back to the original units."
        ),
    )
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--save-model", action="store_true")
    parser.add_argument(
        "--use-gpu",
        action="store_true",
        help="Pass use_gpu=True to model.train().",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run_cpa_benchmark(parse_args())
