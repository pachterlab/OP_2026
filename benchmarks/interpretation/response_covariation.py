"""Do perturbations move cells along the directions in which cells already vary?

The pooled Gaussian model estimates one covariance among programs, Sigma = Omega^-1, from cell-to-cell variation
within conditions. This compares it with the co-variation of the programs across single-perturbation responses,
which the model never uses to estimate Omega.

Per dataset, from the unified ground truth (``<unified-dir>/<ds>_{responses,perturbations,precision}.csv``):

* cell-to-cell correlation among programs: Sigma scaled to unit diagonal;
* between-perturbation correlation: the second moment of the single-perturbation responses across conditions, minus
  the part expected from sampling noise alone, ``mean(1 / n_cells + reference_factor) * Sigma``, scaled to unit
  diagonal (left uncorrected, and flagged, if the correction makes a diagonal entry non-positive);
* similarity: Pearson correlation of the two matrices over all program pairs, with a two-sided permutation p-value
  (program labels of one matrix permuted, plain fraction);
* the same after removing each matrix's own k leading eigen-directions (k = 1, 2, 3), with the share of each
  matrix's structure those directions hold and the absolute cosine between the two matrices' next directions.

Writes ``response_covariation.csv`` (one row per dataset and k) and ``summary.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pair_problems import DATASETS
from ping.predict.reporting import read_precision

N_PERMUTATIONS = 10_000
AXES_REMOVED = (0, 1, 2, 3)


def unit_diagonal(matrix: np.ndarray) -> np.ndarray:
    scale = np.sqrt(np.diag(matrix))
    return matrix / np.outer(scale, scale)


def upper(matrix: np.ndarray) -> np.ndarray:
    return matrix[np.triu_indices(len(matrix), 1)]


def eigen(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues (descending) and eigenvectors (columns) of a symmetric matrix."""
    values, vectors = np.linalg.eigh(matrix)
    order = np.argsort(values)[::-1]
    return values[order], vectors[:, order]


def without_leading(matrix: np.ndarray, k: int) -> np.ndarray:
    values, vectors = eigen(matrix)
    return matrix - (vectors[:, :k] * values[:k]) @ vectors[:, :k].T


def matrix_similarity(a: np.ndarray, b: np.ndarray, rng: np.random.Generator,
                      n_permutations: int = N_PERMUTATIONS) -> tuple[float, float]:
    """Pearson correlation of two symmetric matrices over their off-diagonal entries, and the fraction of label
    permutations of ``a`` whose absolute correlation is at least the observed one."""
    observed = float(np.corrcoef(upper(a), upper(b))[0, 1])
    target = upper(b)
    null = np.empty(n_permutations)
    for i in range(n_permutations):
        order = rng.permutation(len(a))
        null[i] = np.corrcoef(upper(a[np.ix_(order, order)]), target)[0, 1]
    return observed, float((np.abs(null) >= abs(observed)).mean())


def correlation_structures(unified_dir: Path, dataset: str) -> tuple[np.ndarray, np.ndarray, dict]:
    responses = pd.read_csv(unified_dir / f"{dataset}_responses.csv", index_col=0)
    meta = pd.read_csv(unified_dir / f"{dataset}_perturbations.csv", keep_default_na=False).set_index("key")
    programs = list(responses.columns)
    sigma = np.linalg.inv(read_precision(unified_dir / f"{dataset}_precision.csv", programs))
    singles = list(meta.index[meta.role == "single"])
    R = responses.loc[singles].to_numpy(float)
    noise = float((1.0 / meta.loc[singles, "n_cells"].to_numpy(float)
                   + meta.loc[singles, "reference_factor"].to_numpy(float)).mean())
    second_moment = R.T @ R / len(R)
    corrected = second_moment - noise * sigma
    noise_corrected = bool((np.diag(corrected) > 0).all())
    between = unit_diagonal(corrected if noise_corrected else second_moment)
    info = dict(n_programs=len(programs), n_singles=len(singles), noise_corrected=noise_corrected,
                noise_share=float(noise * np.trace(sigma) / np.trace(second_moment)))
    return unit_diagonal(sigma), between, info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--unified-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--datasets", default=",".join(DATASETS))
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    rows = []
    for dataset in args.datasets.split(","):
        cell, between, info = correlation_structures(Path(args.unified_dir), dataset)
        cell_values, cell_vectors = eigen(cell)
        between_values, between_vectors = eigen(between)
        for k in AXES_REMOVED:
            similarity, p_value = matrix_similarity(without_leading(cell, k), without_leading(between, k), rng)
            rows.append(dict(
                dataset=dataset, **info, axes_removed=k, similarity=similarity, permutation_p=p_value,
                n_permutations=N_PERMUTATIONS,
                cell_share_removed=float(cell_values[:k].sum() / cell_values.sum()),
                between_share_removed=float(between_values[:k].sum() / between_values.sum()),
                next_axis_cosine=float(abs(cell_vectors[:, k] @ between_vectors[:, k]))))
    table = pd.DataFrame(rows)
    table.to_csv(out / "response_covariation.csv", index=False)
    (out / "summary.json").write_text(json.dumps(
        {"datasets": args.datasets.split(","), "n_permutations": N_PERMUTATIONS, "axes_removed": list(AXES_REMOVED),
         "unified_dir": str(args.unified_dir)}, indent=2) + "\n")
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
