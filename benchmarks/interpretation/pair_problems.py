"""Inputs shared by the pair-model interpretation analyses.

Each dataset's pair problem is read from the unified ground truth that ``benchmarks/helpers/build_unified_responses.py``
writes (``<unified-dir>/<ds>_{responses,perturbations,pooled_var,precision}.csv``): every pair whose two singles are
profiled, the singles' EB-shrunk effects (``ping.shrinkage.normal_normal_shrinkage``, sampling variance
``pooled_var * (1 / n_cells + reference_factor)``) with their posterior variances, the observed pair responses with
their sampling variances, their additive sums and the pooled Gaussian model's precision (the pair model's metric).

The shrinkage prior is estimated over the dataset's single perturbations, as in the benchmarks.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ping.metrics import cosine, relative_residual_norm
from ping.predict.reporting import read_precision
from ping.shrinkage import normal_normal_shrinkage

DATASETS = ("pbmc", "k562_crispra", "k562_crispri")


@dataclass
class PairProblem:
    dataset: str
    programs: list[str]
    keys: list[str]                  # "A|B", entities sorted
    singles: dict[str, np.ndarray]   # EB-shrunk single effects of every entity in a pair
    triples: list[tuple[str, str, np.ndarray]]  # (a, b, observed pair response), the pair model's training format
    observed: np.ndarray             # pairs x programs
    additive: np.ndarray             # d_A + d_B per pair
    precision: np.ndarray            # programs x programs
    single_variance: dict[str, np.ndarray]  # posterior variance of each shrunk single effect
    pair_variance: list[np.ndarray]  # sampling variance of each observed pair response, in triples order

    @property
    def model_inputs(self) -> dict:
        """Keyword arguments of ``fit_pair_model`` / ``loco_pair_predictions`` besides singles and triples."""
        return {"single_variance": self.single_variance, "pair_variance": self.pair_variance,
                "precision": self.precision}


def load_pair_problem(dataset: str, unified_dir: str | Path = "results/_unified") -> PairProblem:
    u = Path(unified_dir)
    resp = pd.read_csv(u / f"{dataset}_responses.csv", index_col=0)
    meta = pd.read_csv(u / f"{dataset}_perturbations.csv", keep_default_na=False).set_index("key")
    programs = list(resp.columns)
    pooled_var = pd.read_csv(u / f"{dataset}_pooled_var.csv", index_col=0)["pooled_var"].loc[programs].to_numpy()
    precision = read_precision(u / f"{dataset}_precision.csv", programs)

    singles_profiled = set(meta.index[meta.role == "single"])
    keys = [k for k in meta.index[meta.role == "pair"] if set(k.split("|")) <= singles_profiled]
    entities = sorted({e for k in keys for e in k.split("|")})
    rows = list(meta.index[meta.role == "single"])
    info = meta.loc[rows]
    sampling_var = pooled_var[None, :] * (1.0 / info["n_cells"].to_numpy(float)
                                          + info["reference_factor"].to_numpy(float))[:, None]
    shrunk, weights, _ = normal_normal_shrinkage(resp.loc[rows].to_numpy(float), sampling_var)
    singles = {e: shrunk[rows.index(e)] for e in entities}
    single_variance = {e: weights[rows.index(e)] * sampling_var[rows.index(e)] for e in entities}

    observed = resp.loc[keys].to_numpy(float)
    triples = [(*k.split("|"), observed[i]) for i, k in enumerate(keys)]
    pair_info = meta.loc[keys]
    pair_var = pooled_var[None, :] * (1.0 / pair_info["n_cells"].to_numpy(float)
                                      + pair_info["reference_factor"].to_numpy(float))[:, None]
    additive = np.vstack([singles[a] + singles[b] for a, b, _ in triples])
    return PairProblem(dataset, programs, keys, singles, triples, observed, additive, precision, single_variance,
                       list(pair_var))


def pair_scores(observed: np.ndarray, additive: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Mean per-pair cosine, pooled RRMSE, and the share of the observed departure from additivity removed."""
    cos = np.array([cosine(o, p) for o, p in zip(observed, predicted)])
    return dict(n=len(observed), mean_cosine=float(cos.mean()),
                rrmse=relative_residual_norm(observed, predicted),
                departure_removed=float(1 - ((observed - predicted) ** 2).sum() / ((observed - additive) ** 2).sum()))
