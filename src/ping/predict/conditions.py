"""Condition/control matching and empirical-Bayes drug-effect estimation."""

from __future__ import annotations


import numpy as np
import pandas as pd
import scipy.sparse as sp

from ping.shrinkage import normal_normal_shrinkage


def read_pair_metadata(panel_h5ad: str | None, pair_metadata: str | None) -> pd.DataFrame:
    required = ["sample_id", "panel_role", "drug_a", "drug_b", "drug_category_a", "drug_category_b"]
    if pair_metadata is not None:
        metadata = pd.read_csv(pair_metadata)
    elif panel_h5ad is not None:
        try:
            import anndata as ad
        except ImportError as exc:
            raise RuntimeError("--panel-h5ad requires anndata") from exc
        adata = ad.read_h5ad(panel_h5ad, backed="r")
        missing = [column for column in required if column not in adata.obs.columns]
        if missing:
            raise ValueError(f"--panel-h5ad is missing obs columns: {missing}")
        metadata = adata.obs[required].copy()
    else:
        raise ValueError("interaction-pairs requires either --panel-h5ad or --pair-metadata")

    missing = [column for column in required if column not in metadata.columns]
    if missing:
        raise ValueError(f"pair metadata is missing columns: {missing}")
    metadata = metadata[required].copy()
    for column in required:
        metadata[column] = metadata[column].astype(str)
    metadata = metadata.drop_duplicates("sample_id").set_index("sample_id")
    return metadata


def condition_summaries(
    adata,
    condition_ids: list[str],
    condition_col: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (means, pooled_var, n_cells) arrays indexed like condition_ids.

    pooled_var is the within-condition variance pooled across all supplied conditions,
    useful as a sampling-variance estimate for empirical Bayes shrinkage.
    Handles both dense and sparse adata.X without densifying the full matrix.
    """
    X = adata.X
    obs_cond = adata.obs[condition_col].astype(str).to_numpy()
    n_conds = len(condition_ids)
    n_cells = np.zeros(n_conds, dtype=np.float64)

    # Map each cell to its condition index (-1 for cells not in condition_ids)
    cond_to_i = {c: i for i, c in enumerate(condition_ids)}
    cond_codes = np.array([cond_to_i.get(c, -1) for c in obs_cond], dtype=np.intp)
    valid_idx = np.flatnonzero(cond_codes >= 0)
    np.add.at(n_cells, cond_codes[valid_idx], 1)

    # Sparse aggregation matrix W (n_conds × n_cells): W[i,j]=1 iff cell j is in condition i
    W = sp.csr_matrix(
        (np.ones(valid_idx.size), (cond_codes[valid_idx], valid_idx)),
        shape=(n_conds, X.shape[0]),
    )

    # Two sparse matmuls aggregate every condition at once
    if sp.issparse(X):
        X_csr = X.tocsr()
        sums   = np.asarray((W @ X_csr).todense(),          dtype=np.float64)
        sq_sums = np.asarray((W @ X_csr.power(2)).todense(), dtype=np.float64)
    else:
        X_arr  = np.asarray(X, dtype=np.float64)
        sums    = np.asarray(W @ X_arr,           dtype=np.float64)
        sq_sums = np.asarray(W @ np.square(X_arr), dtype=np.float64)

    means = sums / np.maximum(n_cells[:, None], 1.0)
    residual_ss = np.maximum(
        (sq_sums - n_cells[:, None] * np.square(means)).sum(axis=0), 0.0
    )
    total_cells = int(n_cells.sum())
    pooled_var = residual_ss / max(total_cells - n_conds, 1)
    return means, pooled_var, n_cells


def build_condition_index(obs: pd.DataFrame, condition_col: str) -> dict[str, np.ndarray]:
    """Build a {condition_id: row_indices} map in a single O(n_cells) pass.

    Pre-build once and pass to cell_matched_response via condition_index= to avoid
    re-scanning the full obs column on every per-condition call.
    """
    col = obs[condition_col].astype(str).to_numpy()
    index: dict[str, list] = {}
    for i, cid in enumerate(col):
        index.setdefault(cid, []).append(i)
    return {cid: np.asarray(v) for cid, v in index.items()}


def build_control_lookup(
    obs: pd.DataFrame,
    control_indices: np.ndarray,
    batch_col: str,
    cell_type_col: str,
) -> tuple[dict, dict, dict, np.ndarray]:
    """Build (batch×celltype, batch, celltype, all_positions) lookup arrays for controls.

    Pre-build once and pass to matched_control_indices via control_lookup= to avoid
    rebuilding on every per-condition call when control_indices is fixed.
    Returns (bc_arr, b_arr, c_arr, all_pos) where values are positions within
    control_indices (not global obs indices).
    """
    ctrl_batch = obs[batch_col].astype(str).to_numpy()[control_indices]
    ctrl_ctype = obs[cell_type_col].astype(str).to_numpy()[control_indices]
    bc_map: dict[tuple, list] = {}
    b_map: dict[str, list] = {}
    c_map: dict[str, list] = {}
    for i, (b, c) in enumerate(zip(ctrl_batch, ctrl_ctype)):
        bc_map.setdefault((b, c), []).append(i)
        b_map.setdefault(b, []).append(i)
        c_map.setdefault(c, []).append(i)
    return (
        {k: np.asarray(v) for k, v in bc_map.items()},
        {k: np.asarray(v) for k, v in b_map.items()},
        {k: np.asarray(v) for k, v in c_map.items()},
        np.arange(len(control_indices)),
    )


def matched_control_indices(
    obs: pd.DataFrame,
    target_indices: np.ndarray,
    control_indices: np.ndarray,
    batch_col: str,
    cell_type_col: str,
    rng: np.random.Generator,
    control_lookup: tuple | None = None,
) -> np.ndarray:
    """For each target cell, sample one matched control from the same batch and cell type.

    Falls back to batch-only, then cell-type-only, then any control when exact
    matches are unavailable.
    Pass a pre-built control_lookup (from build_control_lookup) when calling in a
    loop with a fixed control set to avoid rebuilding the dicts on every call.
    """
    if control_lookup is None:
        bc_arr, b_arr, c_arr, all_pos = build_control_lookup(
            obs, control_indices, batch_col, cell_type_col
        )
    else:
        bc_arr, b_arr, c_arr, all_pos = control_lookup

    tgt_batch = obs[batch_col].astype(str).to_numpy()[target_indices]
    tgt_ctype = obs[cell_type_col].astype(str).to_numpy()[target_indices]

    selected = np.empty(len(target_indices), dtype=int)
    for i, (b, c) in enumerate(zip(tgt_batch, tgt_ctype)):
        pos = bc_arr.get((b, c))
        if pos is None:
            pos = b_arr.get(b)
        if pos is None:
            pos = c_arr.get(c)
        if pos is None:
            pos = all_pos
        selected[i] = control_indices[rng.choice(pos)]
    return selected


def cell_matched_response(
    adata,
    condition_id: str,
    control_indices: np.ndarray,
    condition_col: str,
    batch_col: str,
    cell_type_col: str,
    rng: np.random.Generator,
    condition_index: dict[str, np.ndarray] | None = None,
    control_lookup: tuple | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Matched-control-subtracted mean response for a single condition.

    Returns (response, target_indices, ctrl_indices) where response is the
    difference of condition and matched-control cell means.
    Pass condition_index (from build_condition_index) and control_lookup (from
    build_control_lookup) when calling in a loop to avoid repeated full-obs scans.
    """
    if condition_index is not None:
        target_indices = condition_index.get(condition_id, np.empty(0, dtype=int))
    else:
        target_indices = np.where(adata.obs[condition_col].astype(str).to_numpy() == condition_id)[0]
    ctrl_indices = matched_control_indices(
        adata.obs, target_indices, control_indices, batch_col, cell_type_col, rng,
        control_lookup=control_lookup,
    )
    X = adata.X
    if sp.issparse(X):
        target = np.asarray(X[target_indices].todense(), dtype=np.float32)
        control = np.asarray(X[ctrl_indices].todense(), dtype=np.float32)
    else:
        target = np.asarray(X[target_indices], dtype=np.float32)
        control = np.asarray(X[ctrl_indices], dtype=np.float32)
    return target.mean(axis=0) - control.mean(axis=0), target_indices, ctrl_indices


def expected_matched_response(
    adata,
    condition_id: str,
    control_indices: np.ndarray,
    condition_col: str,
    batch_col: str,
    cell_type_col: str,
    condition_index: dict[str, np.ndarray] | None = None,
    control_lookup: tuple | None = None,
    return_reference_factor: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic counterpart of ``cell_matched_response``: the condition mean minus the expected matched-control
    mean, i.e. each condition cell is matched to the *mean* of its stratum's controls (same batch and cell type, with
    the same batch-only / cell-type-only / any-control fallbacks as ``matched_control_indices``) instead of one random
    control. This is the expectation of ``cell_matched_response`` over the matched-control draw. With a single cell
    type it reduces to the condition mean minus the cell-weighted mean of its batches' control means.
    Returns ``(response, target_indices)``; with ``return_reference_factor`` also the reference's sampling-variance
    factor sum_s (n_s / N)^2 / m_s (n_s condition cells in stratum s, m_s controls used for it), so that a program
    with within-condition variance sigma^2 has response sampling variance sigma^2 (1 / N + factor)."""
    if condition_index is not None:
        target_indices = condition_index.get(condition_id, np.empty(0, dtype=int))
    else:
        target_indices = np.where(adata.obs[condition_col].astype(str).to_numpy() == condition_id)[0]
    if control_lookup is None:
        control_lookup = build_control_lookup(adata.obs, control_indices, batch_col, cell_type_col)
    bc_arr, b_arr, c_arr, all_pos = control_lookup
    # the condition's own cells only: converting the whole column per call dominates on a large panel
    tgt_batch = adata.obs[batch_col].iloc[target_indices].astype(str).to_numpy()
    tgt_ctype = adata.obs[cell_type_col].iloc[target_indices].astype(str).to_numpy()
    strata = pd.Series(list(zip(tgt_batch, tgt_ctype))).value_counts()
    n_total = max(len(target_indices), 1)
    reference = np.zeros(adata.n_vars, dtype=np.float64)
    factor = 0.0
    for (b, c), count in strata.items():
        pos = bc_arr.get((b, c))
        if pos is None:
            pos = b_arr.get(b)
        if pos is None:
            pos = c_arr.get(c)
        if pos is None:
            pos = all_pos
        reference += count * _row_mean(adata.X, control_indices[pos]).astype(np.float64)
        factor += (count / n_total) ** 2 / len(pos)
    reference /= n_total
    response = _row_mean(adata.X, target_indices).astype(np.float64) - reference
    if return_reference_factor:
        return response, target_indices, factor
    return response, target_indices


def expected_matched_responses(
    adata,
    condition_ids: list[str],
    control_indices: np.ndarray,
    condition_col: str,
    batch_col: str,
    cell_type_col: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``expected_matched_response`` of every condition in ``condition_ids``: (responses, conditions x features;
    cells per condition; the reference's sampling-variance factor per condition)."""
    labels = adata.obs[condition_col].astype(str)
    positions = pd.Series(np.arange(adata.n_obs)).groupby(labels.to_numpy()).indices
    index = {c: np.asarray(positions.get(c, np.empty(0, dtype=int))) for c in condition_ids}
    lookup = build_control_lookup(adata.obs, control_indices, batch_col, cell_type_col)
    responses = np.zeros((len(condition_ids), adata.n_vars), dtype=np.float64)
    n_cells = np.zeros(len(condition_ids), dtype=float)
    factors = np.zeros(len(condition_ids), dtype=float)
    for i, condition in enumerate(condition_ids):
        responses[i], idx, factors[i] = expected_matched_response(
            adata, condition, control_indices, condition_col, batch_col, cell_type_col,
            condition_index=index, control_lookup=lookup, return_reference_factor=True)
        n_cells[i] = len(idx)
    return responses, n_cells, factors


def matched_reference_factor(
    obs: pd.DataFrame,
    target_indices: np.ndarray,
    control_indices: np.ndarray,
    batch_col: str,
    cell_type_col: str,
    control_lookup: tuple | None = None,
    drawn: bool = False,
) -> float:
    """Sampling-variance factor of a condition's matched-control reference: a program with within-condition variance
    sigma^2 has response sampling variance sigma^2 (1 / N + factor), N the condition's cells.

    With n_s of them in stratum s (batch x cell type, same fallbacks as ``matched_control_indices``) and m_s controls
    available to it, the expected reference (``expected_matched_response``) has factor sum_s (n_s / N)^2 / m_s. With
    ``drawn`` the reference is one random matched control per cell, drawn with replacement
    (``cell_matched_response``): the mean of n_s draws from m_s controls has variance
    sigma^2 (1 / n_s + 1 / m_s - 1 / (n_s m_s)), so the factor is sum_s (n_s / N)^2 (1 / n_s + 1 / m_s - 1 / (n_s m_s)).
    Uses no random numbers."""
    if control_lookup is None:
        control_lookup = build_control_lookup(obs, control_indices, batch_col, cell_type_col)
    bc_arr, b_arr, c_arr, all_pos = control_lookup
    tgt_batch = obs[batch_col].astype(str).to_numpy()[target_indices]
    tgt_ctype = obs[cell_type_col].astype(str).to_numpy()[target_indices]
    strata = pd.Series(list(zip(tgt_batch, tgt_ctype))).value_counts()
    n_total = max(len(target_indices), 1)
    factor = 0.0
    for (b, c), count in strata.items():
        pos = bc_arr.get((b, c))
        if pos is None:
            pos = b_arr.get(b)
        if pos is None:
            pos = c_arr.get(c)
        if pos is None:
            pos = all_pos
        m = len(pos)
        per_stratum = 1.0 / m
        if drawn:
            per_stratum += 1.0 / count - 1.0 / (count * m)
        factor += (count / n_total) ** 2 * per_stratum
    return float(factor)


def _row_mean(X, idx: np.ndarray) -> np.ndarray:
    if sp.issparse(X):
        return np.asarray(X[idx].mean(axis=0), dtype=np.float32).reshape(-1)
    return np.asarray(X[idx], dtype=np.float32).mean(axis=0)


def compute_eb_drug_effects(
    single_rows: list[dict],
    drugs: list[str],
    pooled_var: np.ndarray,
    ctrl_n: float,
) -> tuple[dict[str, np.ndarray], dict]:
    """Aggregate per-condition single-drug responses to drug level with EB shrinkage.

    Each entry in single_rows must have keys:
      "drug"     -- drug name (str)
      "response" -- matched-control-subtracted mean program scores (ndarray)
      "n"        -- number of cells in that condition (float)

    Applies normal-normal empirical Bayes shrinkage:
      eb_d = w_d * delta_d,  w_d = tau^2 / (tau^2 + s^2_d)
    where tau^2 is estimated from cross-drug variance minus mean sampling variance,
    and s^2_d = pooled_var * (1/n_d + 1/n_ctrl). If every row also carries
    "reference_factor" (``expected_matched_response(..., return_reference_factor=True)``
    or ``matched_reference_factor``), the control term 1/n_ctrl is replaced by the
    drug's own matched-reference factor: the row's factor for a drug with one row,
    and sum_c (n_c / n_d)^2 f_c for a drug whose response is the cell-weighted mean
    of several conditions' responses (their references taken as independent).

    Returns (drug_eb_dict, posterior_variance_dict, details): each drug's shrunken effect vector and its per-program
    posterior variance w_d s^2_d.
    """
    drug_to_idx = {d: i for i, d in enumerate(drugs)}
    n_programs = pooled_var.shape[0]

    drug_sum = np.zeros((len(drugs), n_programs), dtype=float)
    drug_n_tot = np.zeros(len(drugs), dtype=float)
    ref_factor = np.full(len(drugs), 1.0 / ctrl_n)
    use_factor = bool(single_rows) and all("reference_factor" in r for r in single_rows)
    row_factors: dict[int, list[tuple[float, float]]] = {}
    for r in single_rows:
        d = r["drug"]
        if d not in drug_to_idx:
            continue
        n = float(r["n"])
        drug_sum[drug_to_idx[d]] += r["response"] * n
        drug_n_tot[drug_to_idx[d]] += n
        if use_factor:
            row_factors.setdefault(drug_to_idx[d], []).append((n, float(r["reference_factor"])))
    for idx, pairs in row_factors.items():
        if len(pairs) == 1:
            ref_factor[idx] = pairs[0][1]
        else:
            n_d = sum(n for n, _ in pairs)
            ref_factor[idx] = sum((n / n_d) ** 2 * f for n, f in pairs)
    drug_n_tot = np.maximum(drug_n_tot, 1.0)
    drug_raw = drug_sum / drug_n_tot.reshape(-1, 1)

    # Per-drug sampling variance s^2_dg = sigma_g^2 (1/n_d + 1/n_ctrl), so each
    # drug's shrinkage weight uses its own cell count (the Methods formula and
    # what ping.fit's own EB does), not one panel-mean sampling variance.
    samp_var = pooled_var.reshape(1, -1) * (1.0 / drug_n_tot + ref_factor).reshape(-1, 1)
    drug_eb, weights, _ = normal_normal_shrinkage(drug_raw, samp_var)
    posterior_var = weights * samp_var

    details = {
        "mean_shrinkage_weight": float(np.mean(weights)),
        "median_shrinkage_weight": float(np.median(weights)),
    }
    return ({d: drug_eb[drug_to_idx[d]] for d in drugs}, {d: posterior_var[drug_to_idx[d]] for d in drugs},
            details)


def moment_scale(
    single_effects: pd.DataFrame,
    precision: np.ndarray,
) -> tuple[float, dict]:
    """Compute the moment-matching scale factor for additive drug-pair prediction.

    scale^2 = 2 * E[||delta_d||^2] / E[||delta_a + delta_b||^2]

    with norms in the metric of the pooled Gaussian model's precision matrix (||x||^2 = x Omega x', ``precision``
    in the coordinates of ``single_effects``), the same metric the pair model is fit in -- this is the pair model's
    retention factor estimated from single responses alone. Corrects for norm inflation when summing correlated
    single-drug effects. Returns (scale, details_dict).
    """
    import itertools
    values = single_effects.to_numpy(dtype=float)
    precision = np.asarray(precision, dtype=float)
    if precision.shape != (values.shape[1], values.shape[1]):
        raise ValueError(f"precision is {precision.shape}, expected {(values.shape[1], values.shape[1])}")
    single_norm2 = np.einsum("ij,jk,ik->i", values, precision, values)
    pair_sums = np.vstack([
        values[i] + values[j]
        for i, j in itertools.combinations(range(values.shape[0]), 2)
    ])
    pair_sum_norm2 = np.einsum("ij,jk,ik->i", pair_sums, precision, pair_sums)
    numerator = 2.0 * float(np.mean(single_norm2))
    denominator = float(np.mean(pair_sum_norm2))
    if denominator <= 0 or not np.isfinite(denominator):
        raise ValueError("Cannot compute moment scale from degenerate single-drug effects")
    scale = float(np.sqrt(numerator / denominator))
    return scale, {
        "single_effect_mean_norm2": float(np.mean(single_norm2)),
        "independent_pair_expected_norm2": numerator,
        "empirical_single_sum_mean_norm2": denominator,
        "moment_scale": scale,
    }


def naive_pair_prediction(
    single_effects: pd.DataFrame,
    pairs: pd.DataFrame,
    precision: np.ndarray,
    apply_moment_scale: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Zero-shot naive-sum prediction for two-entity ("pair") conditions:
    predicts each pair's response as the sum of its
    two constituent entities' own single-entity effect vectors, optionally
    moment-scale-corrected (`moment_scale` above). Uses nothing but
    `single_effects` -- no pair data is used in fitting at all -- making
    this the "PING (Moment)" baseline: strict zero-shot additivity,
    corrected for the norm inflation that comes from summing two correlated
    single-entity effects.

    `apply_moment_scale` (default True): when False, the sum is left unscaled -- the intended
    use is EB-shrunk `single_effects`, where the mutually-exclusive
    EB-shrinkage/moment-scaling axis (Methods) means the correction is
    already implicit in the EB shrinkage itself and should not be applied a
    second time. `scale_details["moment_scale"]` is always the same
    population-level diagnostic regardless of whether it was applied, so
    the unscaled case can still be audited against it.

    `single_effects` is indexed by entity id (e.g. drug name or gene
    symbol), one row per entity, with response columns (programs/genes).
    `pairs` has columns "pair_id", "entity_a", "entity_b". A pair is only
    predicted when both its entities are present in `single_effects`'s
    index -- there is no generalization mechanism here for an entity whose
    own single-entity effect isn't available (e.g. a held-out/unseen
    entity), so such pairs are silently omitted rather than defaulting to
    zero or raising.

    Returns (predicted, scale_details): `predicted` is indexed by pair_id
    with the same columns as `single_effects`; `scale_details` is
    `moment_scale`'s own diagnostic dict (plus `"applied"` recording
    `apply_moment_scale`), computed once from all of
    `single_effects` regardless of which pairs get predicted (a
    population-level statistic, not leakage of any one pair's own answer).
    """
    scale, scale_details = moment_scale(single_effects, precision)
    scale_details = {**scale_details, "applied": apply_moment_scale}
    effective_scale = scale if apply_moment_scale else 1.0
    predictable = pairs.loc[
        pairs["entity_a"].isin(single_effects.index) & pairs["entity_b"].isin(single_effects.index)
    ]
    if predictable.empty:
        return pd.DataFrame(columns=single_effects.columns), scale_details
    predicted_rows = {
        str(row["pair_id"]): effective_scale * (
            single_effects.loc[row["entity_a"]].to_numpy(dtype=float)
            + single_effects.loc[row["entity_b"]].to_numpy(dtype=float)
        )
        for _, row in predictable.iterrows()
    }
    predicted = pd.DataFrame.from_dict(predicted_rows, orient="index", columns=single_effects.columns)
    return predicted, scale_details


def read_response_variance(path: str, responses: pd.DataFrame) -> pd.DataFrame:
    """A condition-by-program variance CSV aligned to ``responses``' rows and columns (every response row needs
    finite, non-negative variances)."""
    variance = pd.read_csv(path, index_col=0)
    variance.index = variance.index.astype(str)
    variance.columns = variance.columns.astype(str)
    missing_rows = sorted(set(responses.index.astype(str)) - set(variance.index))
    missing_cols = sorted(set(responses.columns.astype(str)) - set(variance.columns))
    if missing_rows or missing_cols:
        raise ValueError(f"--response-variance lacks rows {missing_rows[:5]} / programs {missing_cols[:5]} "
                         "present in --responses")
    variance = variance.loc[responses.index.astype(str), responses.columns.astype(str)]
    values = variance.to_numpy(dtype=float)
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("--response-variance must be finite and non-negative")
    return variance


def mean_row_variance(variance: pd.DataFrame, sample_ids: list[str]) -> np.ndarray:
    """Per-program variance of the unweighted mean of independent response rows ``sample_ids``: the sum of their
    variances divided by the squared number of rows."""
    rows = variance.loc[list(sample_ids)].to_numpy(dtype=float)
    return rows.sum(axis=0) / len(rows) ** 2


def single_drug_variances(variance: pd.DataFrame, single_details: pd.DataFrame) -> dict[str, np.ndarray]:
    """Per-program variance of each aggregated single-drug response (``aggregate_single_drug_responses``'s mean of
    the drug's single-drug rows)."""
    return {str(r["drug"]): mean_row_variance(variance, str(r["sample_ids"]).split(";"))
            for r in single_details.to_dict("records")}


def aggregate_single_drug_responses(
    responses: pd.DataFrame,
    metadata: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    singles = metadata.loc[metadata["panel_role"] == "single"].copy()
    rows = []
    details = []
    for drug, group in singles.groupby("drug_a", observed=False):
        drug = str(drug)
        sample_ids = [sample_id for sample_id in group.index.astype(str) if sample_id in responses.index]
        if not sample_ids:
            continue
        rows.append(responses.loc[sample_ids].mean(axis=0).to_numpy(dtype=float))
        details.append(
            {
                "drug": drug,
                "category": str(group["drug_category_a"].iloc[0]),
                "n_single_samples": int(len(sample_ids)),
                "sample_ids": ";".join(sample_ids),
            }
        )
    if not rows:
        raise ValueError("No single-drug samples in metadata were present in the response matrix")
    detail = pd.DataFrame(details)
    frame = pd.DataFrame(rows, index=detail["drug"].astype(str), columns=responses.columns)
    return frame, detail
