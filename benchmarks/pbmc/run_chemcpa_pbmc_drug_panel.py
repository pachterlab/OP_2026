#!/usr/bin/env python3
"""Run a chemCPA-style benchmark on the focused PBMC CD3 drug panel.

This runner uses chemCPA's ComPert model with fixed RDKit Morgan fingerprints as
drug embeddings. The benchmark mirrors the CPA/scGen runs: train on controls and
single-drug cells, hold out all pair cells, predict held-out pair program-score
responses from matched control cells, and score condition-level responses in the
same program basis.

Thin wrapper: the actual model lives in benchmarks/helpers/drug_pair_chemcpa.py's
run_chemcpa_benchmark().
This module also defines/exports ``SMILES`` and a 2-arg
``morgan_fingerprints(drugs, n_bits)`` and 3-arg ``covariate_matrices(obs,
args, maps)`` -- several other PBMC scripts
(run_perturbnet_{,loco_}pbmc_drug_panel.py, run_biolord_{,loco_}pbmc_drug_panel.py,
run_chemcpa_full_new_drug_panel.py, prepare_pbmc_full_new_drug_panel.py) import
these names directly from this module with these signatures; keep
these shims in sync with those call sites if this module's own API
changes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "helpers"))
from drug_pair_chemcpa import (
    adversary_loss,
    assign_splits,
    choose_condition_cells,
    cell_matched_response,
    dense,
    drug_matrix,
    evaluate_reconstruction,
    make_loader,
    matched_control_indices,
    metrics_frame,
    morgan_fingerprints as _morgan_fingerprints_shared,
    covariate_matrices as _covariate_matrices_shared,
    predict_pair_response,
    run_chemcpa_benchmark,
    set_requires_grad,
    standardize_train_features,
    summarize_metrics,
    top_residual_programs,
)
from pbmc_utils import clean_json


SMILES = {
    "Belinostat": "O=C(/C=C/c1cccc(S(=O)(=O)Nc2ccccc2)c1)NO",
    "Bortezomib": "B([C@H](CC(C)C)NC(=O)[C@H](CC1=CC=CC=C1)NC(=O)C2=NC=CN=C2)(O)O",
    "Bosutinib": "COc1cc(Nc2c(C#N)cnc3cc(OCCCN4CCN(C)CC4)c(OC)cc23)c(Cl)cc1Cl",
    "Cerdulatinib": "CCS(=O)(=O)N1CCN(c2ccc(Nc3ncc(C(N)=O)c(NC4CC4)n3)cc2)CC1.Cl",
    "Dasatinib": "Cc1nc(Nc2ncc(C(=O)Nc3c(C)cccc3Cl)s2)cc(N2CCN(CCO)CC2)n1",
    "Forsythin": (
        "COC1=C(C=C(C=C1)[C@H]2[C@H]3CO[C@@H]([C@H]3CO2)C4=CC(=C(C=C4)"
        "O[C@H]5[C@@H]([C@H]([C@@H]([C@H](O5)CO)O)O)O)OC)OC"
    ),
    "Halcinonide": (
        "C[C@]12CCC(=O)C=C1CC[C@@H]3[C@@]2([C@H](C[C@]4([C@H]3C[C@@H]5"
        "[C@]4(OC(O5)(C)C)C(=O)CCl)C)O)F"
    ),
    "Motolimod": "CCCN(CCC)C(=O)C1=CC2=C(C=C(C=C2)C3=CC=C(C=C3)C(=O)N4CCCC4)N=C(C1)N",
    "Naproxen Sodium": "C[C@@H](C1=CC2=C(C=C1)C=C(C=C2)OC)C(=O)[O-].[Na+]",
    "Tacrolimus": (
        "C[C@@H]1C[C@@H]([C@@H]2[C@H](C[C@H]([C@@](O2)(C(=O)C(=O)N3"
        "CCCC[C@H]3C(=O)O[C@@H]([C@@H]([C@H](CC(=O)[C@@H](/C=C(/C1)\\C)"
        "CC=C)O)C)/C(=C/[C@@H]4CC[C@H]([C@@H](C4)OC)O)/C)O)C)OC)OC"
    ),
    "Temsirolimus": (
        "COC1CC2CCC(C)C(O)(O2)C(=O)C(=O)N2CCCCC2C(=O)OC(C(C)CC2CCC"
        "(OC(=O)C(C)(CO)CO)C(OC)C2)CC(=O)C(C)/C=C(\\C)C(O)C(OC)C(=O)"
        "C(C)CC(C)/C=C/C=C/C=C/1C"
    ),
    "Vorinostat": "C1=CC=C(C=C1)NC(=O)CCCCCCC(=O)NO",
}


def morgan_fingerprints(drugs: list[str], n_bits: int):
    """2-arg form using this module's own SMILES dict --
    see module docstring for the downstream callers relying on this exact
    signature."""
    return _morgan_fingerprints_shared(drugs, SMILES, n_bits)


def covariate_matrices(obs, args: argparse.Namespace, maps: dict):
    """3-arg form (unconditionally both covariates -- PBMC always has >1 cell
    type, so this is equivalent to the shared module's conditional logic
    here) -- see module docstring for the downstream caller relying on
    this exact signature."""
    return _covariate_matrices_shared(obs, [args.cell_type_col, args.batch_col], maps)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/pbmc_drug_panel_cd3.h5ad")
    parser.add_argument("--output-dir", default="pbmc_drug_panel_chemcpa_gene_space_all_pairs")
    parser.add_argument("--condition-col", default="sample_id")
    parser.add_argument("--batch-col", default="batch")
    parser.add_argument("--cell-type-col", default="cell_type_coarse")
    parser.add_argument("--panel-role-col", default="panel_role")
    parser.add_argument("--drug-a-col", default="drug_a")
    parser.add_argument("--drug-b-col", default="drug_b")
    parser.add_argument("--category-a-col", default="drug_category_a")
    parser.add_argument("--category-b-col", default="drug_category_b")
    parser.add_argument("--max-pairs", type=int, default=0)
    parser.add_argument("--cells-per-condition", type=int, default=0)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-latent", type=int, default=32)
    parser.add_argument("--hidden-width", type=int, default=128)
    parser.add_argument("--hidden-layers", type=int, default=2)
    parser.add_argument("--adversary-width", type=int, default=64)
    parser.add_argument("--adversary-layers", type=int, default=2)
    parser.add_argument("--doser-hidden-width", type=int, default=64)
    parser.add_argument("--fingerprint-bits", type=int, default=512)
    parser.add_argument("--reg-adversary", type=float, default=0.1)
    parser.add_argument("--reg-adversary-cov", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--adversary-learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--adversary-steps", type=int, default=3)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Training/inference device. 'auto' uses CUDA if available, else CPU.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run_chemcpa_benchmark(parse_args(), SMILES)
