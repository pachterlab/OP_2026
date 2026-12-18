"""Summary rows of a benchmark run by scenario: one for all scored conditions and one per group of them.

Every new-drug and prospective scoring script writes its ``prediction_metrics_summary.csv`` through ``summary_rows``,
with the groups from ``role_groups`` (one per ``prediction_role``), ``seen_count_groups`` (by how many of a pair's
drugs were in training) or ``new_drug_scenario_groups`` (single / one unknown / both unknown).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ping.predict import summarize_metric_table

SEEN_COUNT_GROUPS = {"drug_seen0": (0,), "drug_seen1": (1,)}


def summary_rows(
    model: str | None,
    metrics: pd.DataFrame,
    observed: np.ndarray,
    predicted: np.ndarray,
    groups: dict[str, np.ndarray] | None = None,
    rng: np.random.Generator | None = None,
    overall: bool = True,
) -> list[dict]:
    """``summarize_metric_table`` over all conditions (group ``overall``) and over each non-empty group. ``groups``
    maps a group name to row positions in ``metrics`` / ``observed`` / ``predicted``; a group named ``overall``
    replaces the default one. ``model=None`` leaves the ``model`` column out."""
    label = {} if model is None else {"model": model}
    selections = {"overall": np.arange(len(metrics))} if overall else {}
    selections.update(groups or {})
    rows = []
    for name, idx in selections.items():
        idx = np.asarray(idx, dtype=int)
        if idx.size:
            rows.append({**label, "group": str(name),
                         **summarize_metric_table(metrics.iloc[idx], observed[idx], predicted[idx], rng=rng)})
    return rows


def role_groups(metadata: pd.DataFrame, column: str = "prediction_role") -> dict[str, np.ndarray]:
    """Row positions per value of ``column``, in sorted order."""
    values = metadata[column].astype(str).to_numpy()
    return {role: np.flatnonzero(values == role) for role in sorted(set(values))}


def seen_count_groups(
    metadata: pd.DataFrame,
    names: dict[str, tuple[int, ...]] = SEEN_COUNT_GROUPS,
    column: str = "drug_seen_count",
) -> dict[str, np.ndarray]:
    """Row positions whose ``column`` (number of a pair's drugs seen in training) is in each group's counts."""
    return {name: np.flatnonzero(metadata[column].isin(counts).to_numpy()) for name, counts in names.items()}


def new_drug_scenario_groups(metadata: pd.DataFrame) -> dict[str, np.ndarray]:
    """The new-drug scenarios: ``single`` (a held-out drug alone), ``pair_seen1`` (a held-out drug with a training
    drug) and ``pair_seen0`` (two held-out drugs), from ``prediction_role`` and ``drug_seen_count``."""
    role = metadata["prediction_role"].astype(str).to_numpy()
    groups = {"single": np.flatnonzero(role == "single")}
    if "drug_seen_count" in metadata.columns:
        seen = pd.to_numeric(metadata["drug_seen_count"], errors="coerce").to_numpy()
        for name, count in (("pair_seen1", 1), ("pair_seen0", 0)):
            groups[name] = np.flatnonzero((role != "single") & (seen == count))
    return groups
