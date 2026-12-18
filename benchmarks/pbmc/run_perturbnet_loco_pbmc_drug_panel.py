#!/usr/bin/env python3
"""Run PerturbNet in double-aware leave-one-combination-out mode on the PBMC
CD3 drug panel.

Each fold trains on controls, single-drug cells, and all pair cells except one
unordered drug combination. The held-out combination is predicted from matched
control cells. This belongs to the double-aware LOCO benchmark, not the stricter
zero-shot all-pairs-heldout benchmark.

Thin wrapper: the actual model lives in benchmarks/helpers/drug_pair_perturbnet_loco.py's
run_perturbnet_loco_benchmark(),
reusing benchmarks/helpers/drug_pair_perturbnet.py's VAE-backend
fallback, TorchVAE and flow-training helpers.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "helpers"))
from drug_pair_perturbnet_loco import run_perturbnet_loco_benchmark
from run_chemcpa_pbmc_drug_panel import SMILES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/pbmc_drug_panel_cd3.h5ad")
    parser.add_argument("--output-dir", default="pbmc_drug_panel_perturbnet_loco_gene_space")
    parser.add_argument("--condition-col", default="sample_id")
    parser.add_argument("--batch-col", default="batch")
    parser.add_argument("--cell-type-col", default="cell_type_coarse")
    parser.add_argument("--panel-role-col", default="panel_role")
    parser.add_argument("--drug-a-col", default="drug_a")
    parser.add_argument("--drug-b-col", default="drug_b")
    parser.add_argument("--category-a-col", default="drug_category_a")
    parser.add_argument("--category-b-col", default="drug_category_b")
    parser.add_argument("--max-folds", type=int, default=0)
    parser.add_argument("--cells-per-condition", type=int, default=0)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--vae-epochs", type=int, default=80)
    parser.add_argument("--flow-epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--n-latent", type=int, default=10)
    parser.add_argument("--vae-hidden-1", type=int, default=64)
    parser.add_argument("--vae-hidden-2", type=int, default=128)
    parser.add_argument("--vae-learning-rate", type=float, default=1e-3)
    parser.add_argument("--flow-learning-rate", type=float, default=1e-4)
    parser.add_argument("--flow-hidden-width", type=int, default=128)
    parser.add_argument("--flow-hidden-depth", type=int, default=2)
    parser.add_argument("--flow-conditioning-width", type=int, default=128)
    parser.add_argument("--flow-conditioning-depth", type=int, default=2)
    parser.add_argument("--flow-blocks", type=int, default=8)
    parser.add_argument("--fingerprint-bits", type=int, default=512)
    parser.add_argument(
        "--vae-backend",
        choices=("auto", "official-tf1", "torch"),
        default="auto",
        help="Use PerturbNet's TF1 VAE when available, or a local PyTorch VAE fallback.",
    )
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Training/inference device. 'auto' uses CUDA if available, else CPU.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run_perturbnet_loco_benchmark(parse_args(), SMILES)
