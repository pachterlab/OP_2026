"""Helpers for checking PING's program-space outputs against known biology.

* program annotation -- over-representation of curated gene sets among each
  NMF program's top-ranked genes (`rank_program_genes`,
  `hypergeometric_enrichment`, `annotate_programs`; command line:
  ``ping-annotate``);
* on-target alignment -- whether a single-gene perturbation's program-space
  response points along that gene's own loading profile
  (`target_loading_profile`, `on_target_alignment`);
* genetic-interaction coefficients -- Norman et al. (2019)'s decomposition of
  a double perturbation's response onto its two singles' responses
  (`interaction_coefficients`), the same definition GEARS uses for its
  interaction-type analysis.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd


def read_gmt(path: str | Path) -> dict[str, set[str]]:
    """Read an MSigDB-style GMT file into ``{set_name: {gene, ...}}``."""
    gene_sets: dict[str, set[str]] = {}
    with open(path) as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 3:
                continue
            gene_sets[fields[0]] = {g for g in fields[2:] if g}
    return gene_sets


def bh_fdr(pvalues: np.ndarray) -> np.ndarray:
    """Benjamini--Hochberg adjusted p-values (monotone, capped at 1)."""
    p = np.asarray(pvalues, dtype=float)
    n = p.size
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted = np.empty(n)
    adjusted[order] = np.minimum(ranked, 1.0)
    return adjusted


def hypergeometric_enrichment(
    query: Iterable[str],
    gene_sets: Mapping[str, set[str]],
    background: Iterable[str],
    min_size: int = 10,
    max_size: int = 500,
) -> pd.DataFrame:
    """One-sided hypergeometric over-representation test of ``query``.

    Gene sets are first restricted to ``background`` (the genes the programs
    were fit on); sets whose restricted size falls outside
    ``[min_size, max_size]`` are skipped. Returns one row per tested set,
    sorted by p-value, with a BH q-value computed over all tested sets.
    """
    from scipy.stats import hypergeom

    background = set(background)
    query = set(query) & background
    n_background = len(background)
    n_query = len(query)
    rows = []
    for name, members in gene_sets.items():
        members = members & background
        if not (min_size <= len(members) <= max_size):
            continue
        overlap = query & members
        pvalue = hypergeom.sf(len(overlap) - 1, n_background, len(members), n_query)
        rows.append(
            {
                "term": name,
                "set_size": len(members),
                "overlap": len(overlap),
                "expected": n_query * len(members) / n_background,
                "pvalue": float(pvalue),
                "overlap_genes": ",".join(sorted(overlap)),
            }
        )
    table = pd.DataFrame(rows, columns=["term", "set_size", "overlap", "expected", "pvalue", "overlap_genes"])
    table["qvalue"] = bh_fdr(table["pvalue"].to_numpy())
    return table.sort_values("pvalue", kind="stable").reset_index(drop=True)


def rank_program_genes(loadings: pd.DataFrame, ranking: str = "specificity") -> dict[str, list[str]]:
    """Genes ranked for each program of a ``programs x genes`` loading matrix, most characteristic first.

    ``loading`` ranks by the program's own loading ``L[k, g]``. That ranking is dominated by highly expressed genes
    (ribosomal and mitochondrial transcripts top nearly every program in the K562 screens), so ``specificity`` (the
    default) ranks by the gene's z-scored loading across programs, ``(L[k, g] - mean_k L[:, g]) / sd_k L[:, g]``
    (the cNMF convention), over genes whose total squared loading is in the top half: a gene ranks high when it
    belongs to this program more than to the others.
    """
    values = loadings.to_numpy(dtype=float)
    genes = loadings.columns.to_numpy()
    if ranking == "loading":
        return {prog: list(genes[np.argsort(-values[k])]) for k, prog in enumerate(loadings.index)}
    if ranking != "specificity":
        raise ValueError(f"unknown ranking {ranking!r}")
    total = np.sum(values**2, axis=0)
    expressed = total > np.quantile(total, 0.5)
    sd = values.std(axis=0)
    sd[sd <= 0] = np.inf
    z = (values - values.mean(axis=0)) / sd
    z[:, ~expressed] = -np.inf
    return {prog: list(genes[np.argsort(-z[k])][: int(expressed.sum())]) for k, prog in enumerate(loadings.index)}


def annotate_programs(
    loadings: pd.DataFrame,
    collections: Mapping[str, Mapping[str, set[str]]],
    ranking: str = "specificity",
    n_top: int = 100,
    min_size: int = 10,
    max_size: int = 500,
    report_q: float = 0.05,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Label each program with the curated gene sets over-represented among its top genes.

    ``collections`` maps a collection name (e.g. ``"hallmark"``) to its gene sets (``read_gmt``). Each program's top
    ``n_top`` genes (``rank_program_genes``) are tested against every set with ``hypergeometric_enrichment``, on the
    background of all genes the programs were fit on. Returns ``(enrichment, annotations)``: every program x term
    with q < ``report_q``, and one row per program with the best term of each collection (empty when none reaches
    ``report_q``), its q-value and overlap, the number of significant terms, the ten top genes, and ``label`` (the
    first collection's significant term, else the next one's).
    """
    background = list(loadings.columns)
    enrichment_rows = []
    annotation_rows = []
    for program, genes in rank_program_genes(loadings, ranking).items():
        query = genes[:n_top]
        annotation = {"program": program, "top_genes": ",".join(query[:10])}
        for name, gene_sets in collections.items():
            table = hypergeometric_enrichment(query, gene_sets, background, min_size, max_size)
            table.insert(0, "collection", name)
            table.insert(0, "program", program)
            enrichment_rows.append(table.loc[table["qvalue"] < report_q])
            best = table.iloc[0] if len(table) else None
            significant = best is not None and best["qvalue"] < report_q
            annotation[f"{name}_term"] = best["term"] if significant else ""
            annotation[f"{name}_q"] = float(best["qvalue"]) if best is not None else float("nan")
            annotation[f"{name}_overlap"] = int(best["overlap"]) if best is not None else 0
            annotation[f"{name}_n_significant"] = int((table["qvalue"] < report_q).sum())
        labels = [annotation[f"{name}_term"] for name in collections if annotation[f"{name}_term"]]
        annotation["label"] = labels[0] if labels else ""
        annotation_rows.append(annotation)
    return pd.concat(enrichment_rows, ignore_index=True), pd.DataFrame(annotation_rows)


def target_loading_profile(loadings: pd.DataFrame, scale: pd.Series, gene: str) -> np.ndarray:
    """Program-space image of a unit increase in one gene.

    Uses the same linear map as ``benchmarks/helpers/project_gene_response_to_programs.py``:
    a gene-level response ``delta`` projects to program ``k`` as
    ``sum_g L[k, g] * delta_g / s_g / ||L[k]||^2``, so a unit change in gene
    ``g`` alone maps to ``L[:, g] / s_g / ||L[k]||^2``.
    """
    components = loadings.to_numpy(dtype=float)
    denom = np.sum(components**2, axis=1)
    denom[denom <= 0] = 1.0
    column = loadings.columns.get_loc(gene)
    return components[:, column] / float(scale[gene]) / denom


def partner_profile(loadings: pd.DataFrame, gene: str, partners: Iterable[str]) -> np.ndarray:
    """Per-program enrichment of a gene's pathway partners, for the pathway-partner test.

    ``partners`` are genes sharing a curated gene set with ``gene`` (``gene``
    itself is excluded, so its own transcript never contributes). Entry ``k``
    is the share of program ``k``'s squared loading mass on partner genes
    minus the share expected from partner count alone, so a program that
    concentrates on the gene's pathway scores above 0. The gene need not be
    in the basis.
    """
    columns = [g for g in loadings.columns if g in set(partners) and g != gene]
    squared = loadings.to_numpy(dtype=float) ** 2
    total = squared.sum(axis=1)
    total[total <= 0] = 1.0
    share = squared[:, [loadings.columns.get_loc(g) for g in columns]].sum(axis=1) / total
    return share - len(columns) / loadings.shape[1]


def on_target_alignment(
    responses: np.ndarray,
    targets: list[str],
    profiles: Mapping[str, np.ndarray],
    sign: float = 1.0,
    magnitude: bool = False,
    statistic: str = "cosine",
) -> pd.DataFrame:
    """Score how well each response points along its own target's profile.

    ``responses[i]`` is the program-space response of a perturbation of
    ``targets[i]``; ``sign`` is +1 when the perturbation raises the target's
    expression (CRISPRa) and -1 when it lowers it (CRISPRi). For each row
    the score compares ``profile[target]`` with ``sign * response`` (or with
    ``|response|`` when ``magnitude`` is set, for profiles whose programs may
    move either way), by ``statistic`` ("cosine" or "spearman"), and its null
    is the same score computed against every *other* target's profile. The
    returned ``percentile`` is the fraction of null profiles scoring strictly
    below the true one (ties count half), so 0.5 is chance and 1.0 means the
    response matches its own target better than any other gene's profile.
    """
    from scipy.stats import spearmanr

    from .metrics import cosine

    if statistic == "cosine":
        compare = cosine
    elif statistic == "spearman":
        def compare(a, b):
            return float(spearmanr(a, b).statistic)
    else:
        raise ValueError(f"unknown statistic {statistic!r}")
    names = list(profiles)
    profile_matrix = np.vstack([profiles[name] for name in names])
    rows = []
    for response, target in zip(np.asarray(responses, dtype=float), targets):
        signed = np.abs(response) if magnitude else sign * response
        scores = np.array([compare(profile, signed) for profile in profile_matrix])
        own = scores[names.index(target)]
        null = np.delete(scores, names.index(target))
        null = null[np.isfinite(null)]
        percentile = float((np.sum(null < own) + 0.5 * np.sum(null == own)) / len(null)) if len(null) else float("nan")
        rows.append({"target": target, "own_cosine": own, "null_mean_cosine": float(np.mean(null)), "percentile": percentile})
    return pd.DataFrame(rows)


def interaction_coefficients(
    single_a: np.ndarray,
    single_b: np.ndarray,
    double: np.ndarray,
    random_state: int = 1000,
) -> dict[str, float]:
    """Norman et al. (2019) decomposition ``double ~ c1 * single_a + c2 * single_b``.

    Fit by Theil--Sen regression without intercept, with the same settings
    as GEARS's ``get_coeffs``. ``magnitude = sqrt(c1^2 + c2^2)`` (an additive
    pair gives sqrt(2); larger means a synergistic, smaller a buffering
    interaction), ``dominance = |log10(c1 / c2)|`` (0 when both singles
    contribute equally), and ``fit_corr`` is the correlation between the
    fitted and actual double response (low when the double is not a linear
    combination of its singles, i.e. neomorphic).
    """
    from sklearn.linear_model import TheilSenRegressor

    X = np.column_stack([np.asarray(single_a, dtype=float), np.asarray(single_b, dtype=float)])
    y = np.asarray(double, dtype=float).reshape(-1)
    model = TheilSenRegressor(fit_intercept=False, max_subpopulation=int(1e5), max_iter=1000, random_state=random_state)
    model.fit(X, y)
    c1, c2 = (float(c) for c in model.coef_)
    fitted = model.predict(X)
    with np.errstate(divide="ignore", invalid="ignore"):
        dominance = float(np.abs(np.log10(np.abs(c1) / np.abs(c2))))
    return {
        "c1": c1,
        "c2": c2,
        "magnitude": float(np.hypot(c1, c2)),
        "dominance": dominance,
        "fit_corr": float(np.corrcoef(fitted, y)[0, 1]),
    }
