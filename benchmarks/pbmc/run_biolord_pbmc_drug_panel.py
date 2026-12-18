#!/usr/bin/env python3
"""Run biolord on the PBMC all-pairs benchmark (train on controls + single-
drug cells, hold out all pair cells, predict held-out pair responses) --
the biolord analogue of run_chemcpa_pbmc_drug_panel.py.

Like every baseline (PING in program space, baselines in gene space,
projected to compare), this trains on the raw
gene-space panel (--input data/pbmc_drug_panel_cd3.h5ad, the same file
chemCPA/CPA/scGen/CellFlow/PerturbNet use) and writes a gene-space
observed_response.csv/predicted_response.csv -- run
benchmarks/helpers/project_gene_response_to_programs.py afterward (same as every
other method's own _geneinput/seed{s} -> _geneinput/seed{s}/projected step
in workflows/reproduction_workflows.json) to get
the final program-space comparison numbers.

Reuses run_chemcpa_pbmc_drug_panel.py's SMILES table directly, and (via
drug_pair_biolord.py) drug_pair_chemcpa.py's morgan_fingerprints/assign_splits
and run_biolord_full_new_drug_panel.py's observed_and_predicted_response
(the biolord-specific counterfactual-prediction mechanism, dataset-agnostic --
it only assumes a panel_role/drug_a/drug_b/fingerprints schema, which this
dataset shares byte-for-byte with the new-drug panel).

Thin wrapper: the actual model lives in benchmarks/helpers/drug_pair_biolord.py's
run_biolord_benchmark().
The shared descriptor computation tolerates drugs missing from the fingerprint
table -- a no-op for PBMC (every drug here is also profiled alone).

Usage:
  conda activate biolord
  python benchmarks/pbmc/run_biolord_pbmc_drug_panel.py \\
      --seed 0 --output-dir results/pbmc_biolord_geneinput/seed0
  python benchmarks/helpers/project_gene_response_to_programs.py \\
      --gene-response-dir results/pbmc_biolord_geneinput/seed0 \\
      --loadings results/pbmc_drug_panel_ping_programs/gene_program_loadings.csv \\
      --scale results/pbmc_drug_panel_ping_programs/gene_nmf_scale.csv \\
      --output-dir results/pbmc_biolord_geneinput/seed0/projected
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "helpers"))
from drug_pair_biolord import attach_drug_descriptor, condition_drug_descriptor, run_biolord_benchmark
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
    parser.add_argument("--max-pairs", type=int, default=0)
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
    run_biolord_benchmark(parse_args(), SMILES, method_label="biolord all-pairs")
