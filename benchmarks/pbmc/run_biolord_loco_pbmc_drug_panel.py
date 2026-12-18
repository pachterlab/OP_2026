#!/usr/bin/env python3
"""Run biolord in double-aware leave-one-combination-out (LOCO) mode on the
PBMC CD3 drug panel -- the biolord analogue of
run_cellflow_loco_pbmc_drug_panel.py / run_perturbnet_loco_pbmc_drug_panel.py.

Each fold trains on controls + single-drug cells + every pair cell EXCEPT
one unordered drug combination, then predicts that held-out combination
from matched control cells -- 65 folds (PBMC's full pair panel), so this is
a long run (~65 x a few minutes = a few hours per seed, matching CellFlow's
own ~2.5h/seed). Distinct, less-strict benchmark category from the
zero-shot all-pairs-heldout setting (run_biolord_pbmc_drug_panel.py).

GENE-SPACE-then-projected: trains on --input data/pbmc_drug_panel_cd3.h5ad
(the 3000-HVG panel every other PBMC gene-space baseline uses), writes a
gene-space observed_response.csv/predicted_response.csv, then
project_gene_response_to_programs.py with
results/pbmc_drug_panel_ping_programs/gene_program_loadings.csv +
gene_nmf_scale.csv.

Thin wrapper: the actual model lives in benchmarks/helpers/drug_pair_biolord_loco.py's
run_biolord_loco_benchmark().

Usage:
  conda activate biolord
  python benchmarks/pbmc/run_biolord_loco_pbmc_drug_panel.py \\
      --seed 0 --output-dir results/pbmc_biolord_loco_geneinput/seed0
  python benchmarks/helpers/project_gene_response_to_programs.py \\
      --gene-response-dir results/pbmc_biolord_loco_geneinput/seed0 \\
      --loadings results/pbmc_drug_panel_ping_programs/gene_program_loadings.csv \\
      --scale results/pbmc_drug_panel_ping_programs/gene_nmf_scale.csv \\
      --output-dir results/pbmc_biolord_loco_geneinput/seed0/projected
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "helpers"))
from drug_pair_biolord_loco import run_biolord_loco_benchmark
from run_chemcpa_pbmc_drug_panel import SMILES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default="data/pbmc_drug_panel_cd3.h5ad")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--condition-col", default="sample_id")
    parser.add_argument("--batch-col", default="batch")
    parser.add_argument("--cell-type-col", default="cell_type_coarse")
    parser.add_argument("--panel-role-col", default="panel_role")
    parser.add_argument("--drug-a-col", default="drug_a")
    parser.add_argument("--drug-b-col", default="drug_b")
    parser.add_argument("--category-a-col", default="drug_category_a")
    parser.add_argument("--category-b-col", default="drug_category_b")
    parser.add_argument("--fingerprint-bits", type=int, default=512)
    parser.add_argument("--max-folds", type=int, default=0)
    parser.add_argument("--cells-per-condition", type=int, default=0)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--n-latent", type=int, default=32)
    parser.add_argument("--early-stopping-patience", type=int, default=20)
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument(
        "--accelerator", default="auto",
        help="'cpu', 'gpu', or 'auto' (scvi-tools/lightning convention).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run_biolord_loco_benchmark(parse_args(), SMILES, method_label="biolord LOCO (PBMC)")
