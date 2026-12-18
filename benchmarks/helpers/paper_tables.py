"""Constants and small helpers behind the numbers the paper's tables and text quote.

The notebooks in ``notebooks/`` compute those numbers from finished result directories; this module holds what
more than one of them needs.
"""
from __future__ import annotations

import itertools

import numpy as np

# Drug pairs from known singles and some pairs: PING's result directory and each baseline's per-seed directories.
DRUG_LOCO = {
    "PBMC": ("pbmc_ping_pair_model", {
        "CellFlow": "pbmc_cellflow_loco_geneinput/seed{s}/projected_unifiedtruth",
        "PerturbNet": "pbmc_perturbnet_loco_geneinput/seed{s}/projected_unifiedtruth",
        "biolord": "pbmc_biolord_loco_geneinput/seed{s}/projected_unifiedtruth"}),
}
GENETIC_SEEDS = {"norman": (1, 2, 3), "gse146194": (7, 10, 15)}
WEAK_DRUGS = ("Forsythin", "Naproxen Sodium", "Motolimod")  # the PBMC panel's three weakly acting drugs
DOSAGE_DIR = "pbmc_dosage_ping/seed0/dosage_interaction"
DESCRIPTOR_DIR = "pbmc_ping_new_drug_descriptor_lodo_wgenes"


def sign_flip_p(diff: np.ndarray, rng: np.random.Generator, n_draws: int = 20000) -> tuple[float, str]:
    """Two-sided paired sign-flip test of mean(diff) = 0: exact over all 2^n sign patterns for n <= 16, else Monte
    Carlo with ``n_draws`` draws."""
    stat = abs(diff.mean())
    if len(diff) <= 16:
        flips = np.array(list(itertools.product([1, -1], repeat=len(diff))))
        return float(np.mean(np.abs((flips * diff).mean(1)) >= stat - 1e-15)), "exact"
    null = np.abs((rng.choice([-1, 1], size=(n_draws, len(diff))) * diff).mean(1))
    return float((1 + (null >= stat).sum()) / (n_draws + 1)), f"{n_draws} draws"


def latex_cell(x: float) -> str:
    """A table cell to three decimals, negative values in math mode."""
    return f"${x:.3f}$" if x < 0 else f"{x:.3f}"
