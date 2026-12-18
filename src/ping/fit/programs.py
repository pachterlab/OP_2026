"""Input loading, normalization, and gene-program construction."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .args import split_csv


def refuse_to_overwrite_program_output(path: Path, force: bool, what: str = "program-scores output") -> None:
    """Shared guard for any program-basis artifact (gene_program_loadings.csv, a program-scores h5ad): refuse to
    silently overwrite an existing one.

    Every benchmark number in program space depends on the basis it was scored in, so regenerating a basis in
    place invalidates results already computed against it with no error or warning. A new basis goes to a new,
    version-bumped path."""
    if path.exists() and not force:
        raise SystemExit(
            f"Refusing to overwrite existing {what} {path} without an explicit "
            "force flag (--force-refit-programs on ping.fit itself, --rerun on "
            "a prepare_*_program_scores.py script). If you genuinely intend to "
            "replace this basis, delete the existing file/directory first "
            "or pass the force flag explicitly; prefer writing to a "
            "new, version-bumped path over overwriting in place, so any "
            "consumer still pinned to the old path is unaffected."
        )


def read_table(path: Path, args: argparse.Namespace, output_dir: Path) -> tuple[pd.DataFrame, list[str], dict]:
    if path.suffix.lower() == ".h5ad":
        return read_h5ad(path, args, output_dir)

    sep = "\t" if path.suffix.lower() in {".tsv", ".tab"} else ","
    frame = pd.read_csv(path, sep=sep)
    if args.condition_col not in frame.columns:
        raise ValueError(f"condition column {args.condition_col!r} not found in {path}")
    if args.batch_col is not None and args.batch_col not in frame.columns:
        raise ValueError(f"batch column {args.batch_col!r} not found in {path}")

    # A table's program columns are always named by the caller: inferring them from the column types would turn
    # any numeric metadata column (a UMI count, a cluster label, a mitochondrial fraction) into a program.
    program_cols = split_csv(args.program_cols)
    if not program_cols:
        raise ValueError(
            f"--program-cols is required for a csv/tsv input: name the program-score columns of {path} "
            "(comma-separated)"
        )
    missing = [col for col in program_cols if col not in frame.columns]
    if missing:
        raise ValueError(f"program columns not found: {missing}")
    non_numeric = [col for col in program_cols if not pd.api.types.is_numeric_dtype(frame[col])]
    if non_numeric:
        raise ValueError(f"program columns are not numeric: {non_numeric}")

    metadata_cols = [args.condition_col]
    if args.batch_col is not None:
        metadata_cols.append(args.batch_col)
    data = frame[[*metadata_cols, *program_cols]].copy()
    return data, program_cols, {"input_kind": "table", "score_source": "columns"}


def read_h5ad(path: Path, args: argparse.Namespace, output_dir: Path) -> tuple[pd.DataFrame, list[str], dict]:
    try:
        import anndata as ad
    except ImportError as exc:
        raise RuntimeError("reading h5ad requires the anndata package") from exc

    adata = ad.read_h5ad(path)
    if args.condition_col not in adata.obs:
        raise ValueError(f"condition column {args.condition_col!r} not found in adata.obs")
    if args.batch_col is not None and args.batch_col not in adata.obs:
        raise ValueError(f"batch column {args.batch_col!r} not found in adata.obs")

    preproc = {
        "input_kind": "h5ad",
        "normalization": args.normalization,
        "input_layer": args.input_layer,
    }

    if args.n_programs > 0:
        matrix, feature_names = h5ad_matrix(adata, args.input_layer, densify=False)
        # Gene weights need raw counts: the input layer itself when it is normalized here, else layers["counts"].
        if args.normalization != "none":
            counts = matrix
        elif "counts" in adata.layers:
            counts = adata.layers["counts"]
        else:
            raise ValueError(
                "--n-programs needs raw counts for the gene weights: pass a raw-count --input-layer with "
                "--normalization logcp10k/pflog, or provide adata.layers['counts'] with --normalization none"
            )
        matrix = normalize_matrix(matrix, args.normalization, keep_sparse=True)
        scores, basis, gene_table = compute_gene_program_scores(matrix, counts, adata.obs, args)
        program_cols = [f"P{i + 1:02d}" for i in range(args.n_programs)]
        program_frame = pd.DataFrame(scores, index=adata.obs_names, columns=program_cols)
        write_gene_program_outputs(
            output_dir, basis, feature_names, program_cols, args.top_genes_per_program, gene_table=gene_table,
            force=getattr(args, "force_refit_programs", False),
        )
        preproc.update(basis.meta)
        preproc["score_source"] = "weighted_gene_programs"
    elif args.obsm_key is None:
        requested = split_csv(args.program_cols)
        if requested and all(col in adata.obs for col in requested):
            program_frame = adata.obs[requested].apply(pd.to_numeric, errors="coerce")
            program_cols = requested
            preproc["score_source"] = "obs_columns"
        else:
            matrix, feature_names = h5ad_matrix(adata, args.input_layer)
            matrix = normalize_matrix(matrix, args.normalization)
            if getattr(args, "all_genes", False):
                if requested:
                    raise ValueError("--all-genes cannot be combined with --program-cols")
            elif requested:
                feature_to_index = {name: idx for idx, name in enumerate(feature_names)}
                missing = [col for col in requested if col not in feature_to_index]
                if missing:
                    raise ValueError(f"program columns not found in adata.obs or adata.var_names: {missing}")
                select = [feature_to_index[col] for col in requested]
                matrix = matrix[:, select]
                feature_names = requested
            elif matrix.shape[1] > 500:
                raise ValueError(
                    "h5ad matrix input has more than 500 features; pass --n-programs, "
                    "--obsm-key, or --program-cols to define a smaller score matrix"
                )
            program_cols = feature_names
            program_frame = pd.DataFrame(matrix, index=adata.obs_names, columns=program_cols)
            preproc["score_source"] = "h5ad_matrix"
    else:
        if args.obsm_key not in adata.obsm:
            raise ValueError(f"obsm key {args.obsm_key!r} not found in h5ad")
        matrix = adata.obsm[args.obsm_key]
        if hasattr(matrix, "to_numpy"):
            program_frame = pd.DataFrame(matrix.to_numpy(), index=adata.obs_names)
            stored_cols = list(getattr(matrix, "columns", []))
        else:
            matrix = np.asarray(matrix)
            program_frame = pd.DataFrame(matrix, index=adata.obs_names)
            stored_cols = []

        provided_names = split_csv(args.program_names)
        if provided_names:
            if len(provided_names) != program_frame.shape[1]:
                raise ValueError("--program-names length does not match --obsm-key width")
            program_cols = provided_names
        elif stored_cols:
            program_cols = [str(col) for col in stored_cols]
        else:
            for key in (
                f"{args.obsm_key}_columns",
                f"{args.obsm_key}_names",
                f"{args.obsm_key}_features",
            ):
                if key in adata.uns and len(adata.uns[key]) == program_frame.shape[1]:
                    program_cols = [str(col) for col in adata.uns[key]]
                    break
            else:
                width = program_frame.shape[1]
                digits = max(3, int(math.log10(width)) + 1 if width else 3)
                program_cols = [f"P{i + 1:0{digits}d}" for i in range(width)]
        program_frame.columns = program_cols
        preproc["score_source"] = "obsm"
        preproc["obsm_key"] = args.obsm_key

    if args.write_program_scores:
        score_path = (
            Path(args.program_scores_output)
            if args.program_scores_output is not None
            else output_dir / "program_scores.h5ad"
        )
        write_program_score_h5ad(
            score_path, adata.obs, program_frame, program_cols, preproc,
            force=getattr(args, "force_refit_programs", False),
        )
        preproc["program_scores_output"] = str(score_path)

    obs_cols = [args.condition_col]
    if args.batch_col is not None:
        obs_cols.append(args.batch_col)
    data = pd.concat(
        [
            adata.obs[obs_cols].reset_index(drop=True),
            program_frame.reset_index(drop=True),
        ],
        axis=1,
    )
    return data, program_cols, preproc


def write_program_score_h5ad(
    path: Path,
    obs: pd.DataFrame,
    program_frame: pd.DataFrame,
    program_cols: list[str],
    preprocessing: dict,
    force: bool = False,
) -> None:
    import anndata as ad

    refuse_to_overwrite_program_output(path, force, what="program-scores h5ad")
    path.parent.mkdir(parents=True, exist_ok=True)
    score_obs = obs.copy()
    score_var = pd.DataFrame(index=program_cols)
    score_var["program"] = program_cols
    score_adata = ad.AnnData(
        X=program_frame.to_numpy(dtype=np.float32),
        obs=score_obs,
        var=score_var,
    )
    score_adata.uns["ping_program_score_metadata"] = dict(preprocessing)
    score_adata.write_h5ad(path)


def h5ad_matrix(adata, input_layer: str, densify: bool = True) -> tuple[np.ndarray, list[str]]:
    """Read a matrix off ``adata`` for the given layer.

    ``densify=False`` leaves a sparse layer sparse (used ahead of
    ``normalize_matrix(..., "pflog")``, whose Rust backend expects sparse
    CSR input directly -- densifying first and then letting it convert back
    to CSR wastes a full dense allocation and a redundant sparse rebuild for
    no benefit). Every other caller wants dense output.
    """
    if input_layer == "X":
        matrix = adata.X
    else:
        if input_layer not in adata.layers:
            raise ValueError(f"input layer {input_layer!r} not found in adata.layers")
        matrix = adata.layers[input_layer]
    if densify and hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    if densify:
        matrix = np.asarray(matrix, dtype=float)
    if "gene" in adata.var and len(adata.var["gene"]) == adata.n_vars:
        feature_names = [str(name) for name in adata.var["gene"]]
    else:
        feature_names = [str(name) for name in adata.var_names]
    return matrix, feature_names


def normalize_matrix(matrix, method: str, keep_sparse: bool = False):
    """Normalize a cells x genes matrix; dense output unless ``keep_sparse`` and the result is naturally sparse
    (``none`` or ``logcp10k`` of a sparse input), which program discovery uses to avoid densifying every gene."""
    import scipy.sparse as sp

    is_sparse = sp.issparse(matrix)
    if method == "none":
        if is_sparse and keep_sparse:
            return sp.csr_matrix(matrix, dtype=float)
        return np.asarray(matrix.toarray() if is_sparse else matrix, dtype=float)
    has_negative = bool((matrix.data < 0).any()) if is_sparse else bool(np.any(matrix < 0))
    if has_negative:
        raise ValueError(f"{method} normalization expects nonnegative count-like values")
    if method == "pflog":
        try:
            import scclr
        except ImportError as exc:
            raise ImportError(
                "PFlog normalization requires the scclr package. "
                "Install it from https://github.com/cleartools/scclr.git"
            ) from exc
        return scclr.normalize(matrix, target="auto").to_dense()
    if method == "logcp10k":
        if is_sparse:
            totals = np.asarray(matrix.sum(axis=1)).reshape(-1)
            scale = np.divide(10000.0, totals, out=np.zeros_like(totals, dtype=np.float64), where=totals > 0)
            normalized = matrix.multiply(scale[:, None]).tocsr()
            normalized.data = np.log1p(normalized.data)
            if keep_sparse:
                return normalized
            return np.asarray(normalized.toarray(), dtype=float)
        totals = np.asarray(matrix, dtype=float).sum(axis=1, keepdims=True)
        scale = np.divide(10000.0, totals, out=np.zeros_like(totals), where=totals > 0)
        return np.log1p(np.asarray(matrix, dtype=float) * scale)
    raise ValueError(f"unknown normalization method: {method}")


def program_fit_cell_weights(obs: pd.DataFrame, balance_cols: str | None) -> np.ndarray | None:
    """Per-cell weights of the program fit, which uses every cell. ``balance_cols`` names one or more ``obs``
    columns, comma-separated (the condition and the cell type); the cells sharing a value of all of them form a
    group, and a cell of a group with n cells weighs 1 / sqrt(n). A group's total weight then grows as sqrt(n), so
    a large group (the controls, the dominant cell type) does not set the programs alone. Weights are scaled to
    mean 1. With no columns, None: every cell weighs 1."""
    if not balance_cols:
        return None
    inverse, counts = _balance_groups(obs, balance_cols)
    weight = 1.0 / np.sqrt(counts)[inverse]
    return weight * len(weight) / weight.sum()


def _balance_groups(obs: pd.DataFrame, balance_cols: str) -> tuple[np.ndarray, np.ndarray]:
    """(each cell's group index, the groups' cell counts) for the joint categories of the comma-separated columns."""
    cols = [col.strip() for col in balance_cols.split(",") if col.strip()]
    missing = [col for col in cols if col not in obs.columns]
    if missing:
        raise ValueError(f"nmf balance column(s) {missing} not found in adata.obs")
    group = obs[cols[0]].astype(str).to_numpy()
    for col in cols[1:]:
        group = np.char.add(np.char.add(group.astype(str), "\x1f"), obs[col].astype(str).to_numpy().astype(str))
    _, inverse, counts = np.unique(group, return_inverse=True, return_counts=True)
    return inverse, counts


def program_gene_min_cells(obs: pd.DataFrame, balance_cols: str | None) -> int:
    """The number of cells a gene must be detected in to enter program discovery: the median size of the groups of
    ``program_fit_cell_weights`` (condition x cell type). A gene seen in fewer cells than one typical group holds
    cannot carry a response the design resolves; on a screen with many small conditions such genes are numerous,
    vary between cells and not between conditions, and would otherwise take programs of their own. With no
    columns every cell is its own group and the minimum is 1."""
    if not balance_cols:
        return 1
    return int(np.ceil(np.median(_balance_groups(obs, balance_cols)[1])))


@dataclass
class ProgramBasis:
    """A fitted gene-program basis. ``genes`` indexes the weighted genes among the input genes; ``components`` is
    programs x weighted genes (non-negative, unit-norm rows, each gene on at most one program); ``center`` and
    ``scale`` are per weighted gene, so a cell's scores are ((x - center) / scale) @ components'."""

    genes: np.ndarray
    components: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    meta: dict = field(default_factory=dict)


def column_weighted_sums(matrix, cell_weight: np.ndarray | None = None) -> tuple[float, np.ndarray, np.ndarray]:
    """(total weight, per-column weighted sum, per-column weighted sum of squares) of a dense or scipy-sparse
    matrix, rows weighted by ``cell_weight`` (default 1 each); sums, so chunks of cells can be accumulated."""
    import scipy.sparse as sp

    w = np.ones(matrix.shape[0]) if cell_weight is None else np.asarray(cell_weight, dtype=float)
    if sp.issparse(matrix):
        return float(w.sum()), np.asarray(w @ matrix).reshape(-1), np.asarray(w @ matrix.multiply(matrix)).reshape(-1)
    matrix = np.asarray(matrix, dtype=float)
    return float(w.sum()), w @ matrix, w @ matrix**2


def mean_std_from_sums(total_weight: float, total: np.ndarray, total_square: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-column weighted mean and (population) standard deviation from ``column_weighted_sums``."""
    mean = total / total_weight
    return mean, np.sqrt(np.clip(total_square / total_weight - mean**2, 0.0, None))


def gene_fit_scaling(
    mean: np.ndarray,
    std: np.ndarray,
    weight: np.ndarray,
    eligible: np.ndarray | None = None,
    std_clip_percentile: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """From every input gene's mean and standard deviation over the fit cells and its gene weight: (weighted gene
    indices, their centres, their scales = sd / weight). Standard deviations are floored at their
    ``std_clip_percentile``-th percentile over the ``eligible`` genes (boolean mask; default every input gene --
    pass the genes ``gene_program_weights`` scored), so a gene nearly silent in the fit cells is not blown up."""
    weight = np.asarray(weight, dtype=float)
    genes = np.flatnonzero(weight > 0)
    pool = std if eligible is None else std[np.asarray(eligible, dtype=bool)]
    floor = float(np.percentile(pool, std_clip_percentile)) if len(pool) else 0.0
    if not np.isfinite(floor) or floor <= 0:
        positive = pool[pool > 0]
        floor = float(positive.min()) if len(positive) else 1.0
    return genes, mean[genes], np.clip(std[genes], floor, None) / weight[genes]


def scaled_fit_block(block: np.ndarray, center: np.ndarray, scale: np.ndarray,
                     cell_weight: np.ndarray | None = None) -> np.ndarray:
    """The matrix programs are fit on, from the fit cells' normalized expression of the weighted genes (dense,
    float, modified in place and returned): centred, divided by the scale, each row multiplied by the square root
    of its cell weight, so the squared error of the fit is the cell-weighted one."""
    block -= center
    block /= scale
    if cell_weight is not None:
        block *= np.sqrt(np.asarray(cell_weight, dtype=float))[:, None]
    return block


def weighted_fit_matrix(
    fit_matrix,
    weight: np.ndarray,
    eligible: np.ndarray | None = None,
    std_clip_percentile: float = 5.0,
    cell_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The matrix programs are fit on: each weighted gene's normalized expression over the fit cells, centred,
    divided by its standard deviation and multiplied by its gene weight (``gene_program_weights``), with the cells
    weighted by ``cell_weight`` (``program_fit_cell_weights``; default 1 each) in the centres, the standard
    deviations and the fit's squared error.

    ``fit_matrix`` is fit cells x input genes (dense or sparse). Returns (Z, weighted gene indices, their centres,
    their scales = sd / weight); see ``gene_fit_scaling`` and ``scaled_fit_block``."""
    mean, std = mean_std_from_sums(*column_weighted_sums(fit_matrix, cell_weight))
    genes, center, scale = gene_fit_scaling(mean, std, weight, eligible, std_clip_percentile)
    block = fit_matrix[:, genes]
    block = np.array(block.toarray() if hasattr(block, "toarray") else block, dtype=float)
    return scaled_fit_block(block, center, scale, cell_weight), genes, center, scale


def _initial_program_mixing(G: np.ndarray, rank: int, rng: np.random.Generator) -> np.ndarray:
    """k-means++-style start: ``rank`` single genes' profiles, each drawn in proportion to the energy the profiles
    chosen so far leave unexplained. Returns the genes x programs matrix A with cell scores W = Z A."""
    gene_sq = np.diag(G).copy()
    residual = gene_sq.copy()
    A = np.zeros((G.shape[0], rank))
    for k in range(rank):
        prob = np.clip(residual, 0.0, None)
        gene = rng.choice(G.shape[0], p=prob / prob.sum())
        A[gene, k] = 1.0
        proj = np.maximum(G[gene], 0.0)
        residual = np.minimum(residual, gene_sq - proj**2 / G[gene, gene])
    return A


def _assign_genes(G: np.ndarray, A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The optimal disjoint non-negative loadings for cell scores W = Z A: each gene joins the program whose score
    it follows best with a non-negative coefficient. Returns (programs x genes loadings with unit-norm rows, each
    gene's program or -1)."""
    AG = A.T @ G
    proj = np.maximum(AG, 0.0)
    w_sq = np.einsum("kj,jk->k", AG, A)
    w_sq[w_sq <= 0] = 1.0
    gain = proj**2 / w_sq[:, None]
    label = gain.argmax(axis=0)
    genes = np.arange(G.shape[0])
    H = np.zeros_like(proj)
    H[label, genes] = proj[label, genes] / w_sq[label]
    label = np.where(gain[label, genes] > 0, label, -1)
    norm = np.linalg.norm(H, axis=1)
    return H / np.where(norm > 0, norm, 1.0)[:, None], label


def _fit_programs_once(G: np.ndarray, rank: int, seed: int, max_iter: int) -> tuple[np.ndarray, float, int]:
    """One start of the program fit on the gene-by-gene matrix G = Z'Z. The cell scores are always W = Z A for a
    genes x programs matrix A (single gene profiles at the start, the loadings H' afterwards), so every quantity
    the fit needs -- W'Z = A'G, the score norms, the explained energy tr(H G H') -- is a function of G alone."""
    rng = np.random.default_rng(seed)
    gene_sq = np.diag(G).copy()
    A = _initial_program_mixing(G, rank, rng)
    label_prev = None
    for iteration in range(max_iter):
        H, label = _assign_genes(G, A)
        empty = np.flatnonzero(~H.any(axis=1))
        if empty.size:
            # Re-seed an empty program with the gene the current programs explain worst.
            residual = gene_sq - np.einsum("kj,kj->j", H, H @ G)
            for k, gene in zip(empty, np.argsort(-residual)):
                H[:, gene] = 0.0
                H[k, gene] = 1.0
                label[gene] = k
            norm = np.linalg.norm(H, axis=1)
            H = H / np.where(norm > 0, norm, 1.0)[:, None]
        A = H.T
        if label_prev is not None and np.array_equal(label, label_prev):
            break
        label_prev = label
    return H, float(np.einsum("kj,kj->", H, H @ G) / gene_sq.sum()), iteration + 1


def matched_program_cosine(reference: np.ndarray, other: np.ndarray) -> float:
    """Mean cosine between the programs of two fits after the best one-to-one matching."""
    from scipy.optimize import linear_sum_assignment

    def unit(H):
        return H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-300)

    cos = unit(reference) @ unit(other).T
    rows, cols = linear_sum_assignment(-cos)
    return float(cos[rows, cols].mean())


def fit_gene_programs(
    Z: np.ndarray,
    rank: int,
    seed: int,
    max_iter: int = 500,
    restarts: int = 10,
) -> tuple[np.ndarray, dict]:
    """Gene programs of the centred, weighted matrix Z (cells x genes): minimise ||Z - W H||^2 over loadings
    H >= 0 with orthonormal rows -- so every gene loads on at most one program -- and unconstrained cell scores W.

    Given W, each gene joins the program whose score it follows best with a non-negative coefficient; given H,
    W = Z H'. The iteration runs on the gene-by-gene matrix Z'Z, so its cost does not grow with the number of
    cells. Both steps are exact minimisers, so the explained energy ||Z H'||^2 / ||Z||^2 never decreases, and
    the fit stops when no gene changes program. The best of ``restarts`` starts (seeds ``seed``, ``seed + 1``, ...)
    by explained energy is returned, and is a deterministic function of (Z, rank, seed) up to floating-point ties.
    Returns (H, {explained_energy, explained_energy_by_restart, iterations_by_restart, best_restart,
    restart_agreement = mean matched cosine between the best fit and each other restart})."""
    Z = np.asarray(Z, dtype=float)
    return fit_gene_programs_from_gram(Z.T @ Z, rank, seed, max_iter, restarts)


def fit_gene_programs_from_gram(
    G: np.ndarray,
    rank: int,
    seed: int,
    max_iter: int = 500,
    restarts: int = 10,
) -> tuple[np.ndarray, dict]:
    """``fit_gene_programs`` given the gene-by-gene matrix G = Z'Z, for callers that fit one matrix many times."""
    if restarts < 1:
        raise ValueError("restarts must be >= 1")
    n_informative = int(np.count_nonzero(np.diag(G) > 0))
    if rank >= n_informative:
        raise ValueError(f"cannot fit {rank} programs on {n_informative} weighted genes with nonzero variance")
    fits = [_fit_programs_once(G, rank, seed + restart, max_iter) for restart in range(restarts)]
    energies = [fit[1] for fit in fits]
    best = int(np.argmax(energies))
    H = fits[best][0]
    others = [matched_program_cosine(H, fit[0]) for i, fit in enumerate(fits) if i != best]
    meta = {"explained_energy": energies[best], "explained_energy_by_restart": energies,
            "iterations_by_restart": [fit[2] for fit in fits], "best_restart": best,
            "restart_agreement": float(np.mean(others)) if others else float("nan")}
    return H, meta


def fit_program_basis(
    Z: np.ndarray,
    genes: np.ndarray,
    center: np.ndarray,
    scale: np.ndarray,
    rank: int,
    seed: int = 0,
    max_iter: int = 500,
    restarts: int = 10,
) -> ProgramBasis:
    """``fit_gene_programs`` on a fit matrix Z with its gene indices, centres and scales, as a ``ProgramBasis``."""
    components, meta = fit_gene_programs(Z, rank, seed, max_iter, restarts)
    meta = {"n_programs": int(rank), "nmf_restarts": int(restarts), "nmf_max_iter": int(max_iter),
            "nmf_seed": int(seed), "nmf_fit_cells": int(Z.shape[0]), "n_features_for_nmf": int(len(genes)), **meta}
    return ProgramBasis(genes=genes, components=components, center=center, scale=scale, meta=meta)


def discover_gene_programs(
    fit_matrix,
    weight: np.ndarray,
    rank: int,
    seed: int = 0,
    max_iter: int = 500,
    restarts: int = 10,
    eligible: np.ndarray | None = None,
    std_clip_percentile: float = 5.0,
    cell_weight: np.ndarray | None = None,
) -> ProgramBasis:
    """Fit ``rank`` gene programs on the normalized expression of the fit cells (cells x input genes, dense or
    sparse) with gene weights from ``gene_program_weights`` and cell weights from ``program_fit_cell_weights``:
    ``weighted_fit_matrix`` then ``fit_program_basis``."""
    Z, genes, center, scale = weighted_fit_matrix(fit_matrix, weight, eligible, std_clip_percentile, cell_weight)
    basis = fit_program_basis(Z, genes, center, scale, rank, seed, max_iter, restarts)
    basis.meta["nmf_std_clip_percentile"] = float(std_clip_percentile)
    return basis


def project_program_scores(matrix, basis: ProgramBasis) -> np.ndarray:
    """Program scores of every row of ``matrix`` (cells x input genes, normalized, dense or sparse): the
    least-squares coefficient of each cell's centred, scaled expression on each program's loading vector,
    ((x - center) / scale) @ H' / diag(H H'). Signed and linear in expression."""
    denom = np.sum(basis.components**2, axis=1)
    denom[denom <= 0] = 1.0
    projector = (basis.components / basis.scale).T / denom
    block = matrix[:, basis.genes]
    scores = block @ projector
    scores = np.asarray(scores.toarray() if hasattr(scores, "toarray") else scores, dtype=float)
    return scores - basis.center @ projector


def project_response_to_programs(
    deltas: pd.DataFrame,
    loadings: pd.DataFrame,
    scale: pd.Series,
    max_missing_fraction: float = 0.01,
) -> pd.DataFrame:
    """Gene-space responses (conditions x genes, differences of normalized expression) in program space: the same
    linear map as ``project_program_scores``, (delta / scale) @ H' / diag(H H'), whose centre cancels in a
    difference. ``loadings`` (programs x genes) and ``scale`` are a basis's ``gene_program_loadings.csv`` and
    ``gene_nmf_scale.csv``. Basis genes absent from ``deltas`` contribute zero when they are at most
    ``max_missing_fraction`` of the basis (two gene-naming conventions can disagree on a handful of genes);
    more than that raises."""
    genes = loadings.columns
    missing = set(genes) - set(deltas.columns)
    if missing:
        frac_missing = len(missing) / len(genes)
        if frac_missing > max_missing_fraction:
            raise ValueError(
                f"gene response is missing {len(missing)} genes present in the loadings, e.g. {sorted(missing)[:5]}")
        print(f"  [warn] gene response is missing {len(missing)}/{len(genes)} ({frac_missing:.2%}) genes present "
              f"in the loadings (e.g. {sorted(missing)[:5]}) -- zero-filling, not a real alignment bug at this scale")
        deltas = deltas.copy()
        for gene in missing:
            deltas[gene] = 0.0
    delta_aligned = deltas[genes].to_numpy(dtype=float)
    scale_aligned = scale.reindex(genes).to_numpy(dtype=float)
    delta_scaled = delta_aligned / scale_aligned
    components = loadings.to_numpy(dtype=float)
    denom = np.sum(components**2, axis=1)
    denom[denom <= 0] = 1.0
    projected = delta_scaled @ components.T / denom.reshape(1, -1)
    return pd.DataFrame(projected, index=deltas.index, columns=loadings.index)


def read_program_basis(basis_dir: Path, feature_names: list[str]) -> ProgramBasis:
    """Load a basis written by ``write_gene_program_outputs`` for scoring a matrix whose columns are
    ``feature_names`` (every basis gene must be among them)."""
    basis_dir = Path(basis_dir)
    loadings = pd.read_csv(basis_dir / "gene_program_loadings.csv", index_col=0)
    scale = pd.read_csv(basis_dir / "gene_nmf_scale.csv", index_col=0)["scale"]
    center = pd.read_csv(basis_dir / "gene_nmf_center.csv", index_col=0)["center"]
    position = {name: i for i, name in enumerate(feature_names)}
    missing = [gene for gene in loadings.columns if gene not in position]
    if missing:
        raise ValueError(f"{len(missing)} basis genes are not in the matrix, e.g. {missing[:5]}")
    return ProgramBasis(
        genes=np.array([position[gene] for gene in loadings.columns]),
        components=loadings.to_numpy(dtype=float),
        center=center.reindex(loadings.columns).to_numpy(dtype=float),
        scale=scale.reindex(loadings.columns).to_numpy(dtype=float),
    )


def compute_gene_program_scores(
    matrix,
    counts,
    obs: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[np.ndarray, ProgramBasis, pd.DataFrame]:
    """Program discovery end to end for data held in memory: gene weights from the raw ``counts`` of all cells
    (``gene_program_weights``), programs fit on the normalized ``matrix`` of all cells with the cell weights of
    ``program_fit_cell_weights``, every cell scored. ``matrix`` and ``counts`` are cells x genes over the same
    genes, dense or sparse. Returns (cell x program scores, the basis, the per-gene weight table)."""
    weight, table, weight_meta = gene_program_weights(
        *cp10k_gene_moments(counts), matrix.shape[0], program_gene_min_cells(obs, args.nmf_balance_cols))
    basis = discover_gene_programs(matrix, weight, args.n_programs, args.nmf_seed, args.nmf_max_iter,
                                   args.nmf_restarts, eligible=table["matched_deviation"].notna().to_numpy(),
                                   cell_weight=program_fit_cell_weights(obs, args.nmf_balance_cols))
    basis.meta.update({"nmf_balance_cols": args.nmf_balance_cols or "", **weight_meta})
    return project_program_scores(matrix, basis), basis, table


GENE_WEIGHT_FDR = 0.05


def cp10k_gene_moments(counts) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-gene (number of cells expressing, sum, sum of squares) of CP10K-normalized raw counts (cells x genes,
    sparse or dense); sums rather than means, so chunks of cells can be accumulated."""
    import scipy.sparse as sp

    counts = sp.csr_matrix(counts, dtype=np.float64)
    totals = np.asarray(counts.sum(axis=1)).reshape(-1)
    cp10k = sp.diags(np.divide(1e4, totals, out=np.zeros_like(totals), where=totals > 0)) @ counts
    return (np.asarray(counts.getnnz(axis=0)).reshape(-1), np.asarray(cp10k.sum(axis=0)).reshape(-1),
            np.asarray(cp10k.multiply(cp10k).sum(axis=0)).reshape(-1))


def mirror_null_threshold(deviation: np.ndarray, fdr: float) -> float:
    """Smallest threshold t > 0 at which the estimated false-discovery rate of {deviation >= t} is at most ``fdr``.

    The null is the mirror image of the negative deviations: scatter alone carries a gene as far above zero as it
    carries another below, so (1 + #{deviation <= -t}) / #{deviation >= t} estimates the share of the genes above t
    that are there by scatter. Returns ``inf`` when no threshold qualifies."""
    above = np.sort(deviation[deviation > 0])
    below = np.sort(-deviation[deviation < 0])
    n_above = len(above) - np.arange(len(above))
    n_below = len(below) - np.searchsorted(below, above, side="left")
    passing = np.flatnonzero((n_below + 1) / n_above <= fdr)
    return float(above[passing[0]]) if passing.size else float("inf")


def nonincreasing_median_fit(values: np.ndarray) -> np.ndarray:
    """The non-increasing sequence closest to ``values`` in summed absolute deviation (pool adjacent violators:
    neighbouring values that break the order are pooled and replaced by their median)."""
    blocks: list[np.ndarray] = []
    medians: list[float] = []
    for value in np.asarray(values, dtype=float):
        blocks.append(np.array([value]))
        medians.append(float(value))
        while len(blocks) > 1 and medians[-2] < medians[-1]:
            merged = np.concatenate([blocks[-2], blocks[-1]])
            blocks[-2:] = [merged]
            medians[-2:] = [float(np.median(merged))]
    return np.concatenate([np.full(len(block), median) for block, median in zip(blocks, medians)])


def _nonincreasing_fit_error(values: np.ndarray) -> np.ndarray:
    """Squared error of the best non-increasing least-squares fit to ``values[:i + 1]``, for every i."""
    sums: list[float] = []
    counts: list[int] = []
    squares: list[float] = []
    total = 0.0
    error = np.empty(len(values))
    for i, value in enumerate(values):
        sums.append(float(value))
        counts.append(1)
        squares.append(float(value) ** 2)
        while len(sums) > 1 and sums[-2] / counts[-2] < sums[-1] / counts[-1]:
            total -= (squares[-2] - sums[-2] ** 2 / counts[-2]) + (squares[-1] - sums[-1] ** 2 / counts[-1])
            sums[-2:] = [sums[-2] + sums[-1]]
            counts[-2:] = [counts[-2] + counts[-1]]
            squares[-2:] = [squares[-2] + squares[-1]]
            total += squares[-1] - sums[-1] ** 2 / counts[-1]
        error[i] = total
    return error


def falling_then_rising_fit(values: np.ndarray) -> tuple[np.ndarray, int]:
    """The least-squares fit to ``values`` that is non-increasing up to a turning point and non-decreasing after
    it, the turning point being the one with the smallest squared error. Returns (fit, number of values before the
    turn)."""
    from sklearn.isotonic import IsotonicRegression

    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return values.copy(), len(values)
    falling = _nonincreasing_fit_error(values)
    rising = _nonincreasing_fit_error(values[::-1])[::-1]
    turn = int(np.argmin(falling + np.append(rising[1:], 0.0))) + 1
    fit = np.empty(len(values))
    fit[:turn] = IsotonicRegression(increasing=False).fit_transform(np.arange(turn), values[:turn])
    if turn < len(values):
        fit[turn:] = IsotonicRegression(increasing=True).fit_transform(np.arange(len(values) - turn), values[turn:])
    return fit, turn


def gene_program_weights(
    n_expressed: np.ndarray,
    cp_sum: np.ndarray,
    cp_sumsq: np.ndarray,
    n_cells: int,
    min_gene_cells: int,
    fdr: float = GENE_WEIGHT_FDR,
) -> tuple[np.ndarray, pd.DataFrame, dict]:
    """PING's gene weights for program discovery, the same rule for every dataset; no condition labels are used.

    Inputs are ``cp10k_gene_moments`` sums over ``n_cells`` cells. Every gene expressed in at least
    ``min_gene_cells`` cells (``program_gene_min_cells``) is compared with the genes expressed at its level, through its log coefficient of
    variation (CV) of CP10K expression. Nothing but two shapes is assumed -- no trend formula, bins or bandwidth:

    1. *The typical gene.* The typical log CV does not rise with expression: it is the non-increasing median fit
       of log CV over the genes ordered by mean expression (``nonincreasing_median_fit``). A gene's excess is its
       log CV above this.
    2. *The scatter of typical genes.* A gene with no excess variance still lands above the typical value half the
       time. The size of that scatter is read from the genes below the typical value, whose squared excess is
       fit by a curve that falls with expression and may rise again among the most expressed genes
       (``falling_then_rising_fit``). Genes are kept when their excess, in units of this scatter, is above
       ``mirror_null_threshold`` at false-discovery rate ``fdr``.
    3. *How much each kept gene counts.* exp(-2 excess) is the share of the gene's variance a typical gene at
       its expression level would have, so the gene enters program discovery in units of the standard deviation
       of its excess variance: weight = sqrt(1 - exp(-2 excess)), which multiplies its z-scored expression.

    Returns (weight per input gene, zero for genes not kept; a per-gene table with columns ``n_cells_expressed``,
    ``cp10k_mean``, ``log_cv``, ``log_cv_excess``, ``matched_deviation`` (NaN for genes not compared), ``weight``;
    {n_prevalent, gene_weight_fdr, gene_weight_deviation_threshold, n_genes_above_typical, n_genes_weighted, ...})."""
    n_expressed = np.asarray(n_expressed)
    mean = np.asarray(cp_sum, dtype=float) / max(n_cells, 1)
    var = np.asarray(cp_sumsq, dtype=float) / max(n_cells, 1) - mean ** 2
    prevalent = (n_expressed >= min_gene_cells) & (mean > 0) & (var > 0) & np.isfinite(mean) & np.isfinite(var)
    index = np.flatnonzero(prevalent)
    index = index[np.argsort(mean[index], kind="stable")]  # by expression; ties keep gene order
    log_cv = 0.5 * np.log(var[index]) - np.log(mean[index])
    excess = log_cv - nonincreasing_median_fit(log_cv)
    below = np.flatnonzero(excess < 0)
    deviation = np.zeros(len(index))
    turn_mean = float("nan")
    if below.size:
        squared_scatter, turn = falling_then_rising_fit(excess[below] ** 2)
        scale = np.sqrt(np.interp(np.arange(len(index)), below, squared_scatter))
        deviation = np.divide(excess, scale, out=np.zeros(len(index)), where=scale > 0)
        if turn < below.size:
            turn_mean = float(mean[index[below[turn]]])
    threshold = mirror_null_threshold(deviation, fdr)
    kept = deviation >= threshold
    weight = np.zeros(len(mean))
    weight[index[kept]] = np.sqrt(np.clip(1.0 - np.exp(-2.0 * excess[kept]), 0.0, None))
    columns = {name: np.full(len(mean), np.nan) for name in ("log_cv", "log_cv_excess", "matched_deviation")}
    columns["log_cv"][index] = log_cv
    columns["log_cv_excess"][index] = excess
    columns["matched_deviation"][index] = deviation
    table = pd.DataFrame({"n_cells_expressed": n_expressed, "cp10k_mean": mean, **columns, "weight": weight})
    meta = {"min_gene_cells": int(min_gene_cells), "n_prevalent": int(len(index)),
            "gene_weight_fdr": float(fdr), "gene_weight_deviation_threshold": threshold,
            "gene_weight_scatter_turn_cp10k_mean": turn_mean,
            "n_genes_above_typical": int((excess > 0).sum()), "n_genes_weighted": int((weight > 0).sum())}
    return weight, table, meta


def write_gene_program_outputs(
    output_dir: Path,
    basis: ProgramBasis,
    feature_names: list[str],
    program_cols: list[str],
    top_n: int,
    gene_table: pd.DataFrame | None = None,
    force: bool = False,
) -> None:
    """Write a program basis: ``gene_program_loadings.csv`` (programs x weighted genes), ``gene_nmf_scale.csv`` and
    ``gene_nmf_center.csv`` (the per-gene scale and centre of ``project_program_scores``),
    ``gene_program_top_genes.csv`` and, when given, the per-gene weight table of ``gene_program_weights``
    (``gene_program_weights.csv``, every input gene). ``feature_names`` names every input gene.

    A gene-space response delta d (e.g. another method's predicted response) maps into this basis as
    (d / scale) @ loadings' -- the centre cancels in a difference of two expression vectors."""
    loadings_path = output_dir / "gene_program_loadings.csv"
    refuse_to_overwrite_program_output(loadings_path, force, what="program basis")
    names = [feature_names[i] for i in basis.genes]
    loading = pd.DataFrame(basis.components, index=program_cols, columns=names)
    loading.to_csv(loadings_path)

    top = {}
    for program in program_cols:
        weights = loading.loc[program].sort_values(ascending=False)
        members = list(weights.index[weights > 0][:top_n])
        top[program] = members + [""] * (top_n - len(members))
    pd.DataFrame(top).to_csv(output_dir / "gene_program_top_genes.csv", index=False)

    pd.Series(basis.scale, index=names, name="scale").to_csv(output_dir / "gene_nmf_scale.csv")
    pd.Series(basis.center, index=names, name="center").to_csv(output_dir / "gene_nmf_center.csv")
    if gene_table is not None:
        gene_table.assign(gene=feature_names).set_index("gene").to_csv(output_dir / "gene_program_weights.csv")
