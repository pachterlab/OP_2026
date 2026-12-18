#!/usr/bin/env python3
"""Run CellFlow on the focused PBMC drug-combination panel.

CellFlow natively accepts perturbation combinations, so the benchmark trains on
controls plus observed single-drug cells and predicts all held-out pair
conditions from matched control cells. The model sees pair identities only at
prediction time; pair cells are excluded from training.

Thin wrapper: the actual model lives in benchmarks/helpers/drug_pair_cellflow.py's
run_cellflow_benchmark().
Also re-exports several names (NULL_DRUG, prepare_drug_columns, etc.) that run_cellflow_loco_pbmc_drug_panel.py imports from this module by
name -- keep this import list in sync with theirs if it ever needs to shrink.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "helpers"))
from drug_pair_cellflow import (
    NULL_DRUG,
    choose_condition_cells,
    cell_matched_response,
    dense,
    load_drug_representations,
    matched_control_indices,
    metrics_frame,
    prepare_drug_columns,
    run_cellflow_benchmark,
    summarize_metrics,
)
from pbmc_utils import clean_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/pbmc_drug_panel_cd3.h5ad")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--fingerprints-csv",
        default="pbmc_drug_profiling_descriptor_inputs/drug_morgan_fingerprints.csv",
    )
    parser.add_argument("--condition-col", default="sample_id")
    parser.add_argument("--panel-role-col", default="panel_role")
    parser.add_argument("--drug-a-col", default="drug_a")
    parser.add_argument("--drug-b-col", default="drug_b")
    parser.add_argument("--category-a-col", default="drug_category_a")
    parser.add_argument("--category-b-col", default="drug_category_b")
    parser.add_argument("--batch-col", default="batch")
    parser.add_argument("--cell-type-col", default="cell_type_coarse")
    parser.add_argument("--max-pairs", type=int, default=0)
    parser.add_argument("--cells-per-condition", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-iterations", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--condition-embedding-dim", type=int, default=32)
    parser.add_argument("--time-freqs", type=int, default=32)
    parser.add_argument("--time-width", type=int, default=64)
    parser.add_argument("--hidden-width", type=int, default=64)
    parser.add_argument("--decoder-width", type=int, default=64)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--predict-max-steps", type=int, default=512)
    parser.add_argument("--top-n", type=int, default=10)
    return parser.parse_args()


if __name__ == "__main__":
    run_cellflow_benchmark(parse_args())
