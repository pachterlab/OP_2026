#!/usr/bin/env python3
"""Re-score an existing prediction directory against a shared canonical
observed response, matching rows by key columns instead of condition_id.

PING and the projected baselines each write their own observed
response (different matched-control draws and, for PING, a program-space
rather than projected-gene-space construction); rescoring puts every method
on one ground truth. A baseline's
already-projected ``predicted_response.csv`` is a fixed linear map of
its gene-space output and is reused as-is. Only ``observed_response.csv``
and everything derived from it are rewritten here.

Rows are matched on ``--key-cols`` (default ``prediction_role,combo_key``)
between the directory's ``prediction_conditions.csv`` and the canonical's
``<canonical>.conditions.csv`` sidecar (written by ``canonical_observed.py``),
because condition_id conventions differ between methods (a both-held-out
pair appears once for PING but once per held-out drug for the baselines).

Rewrites: observed_response.csv, prediction_residual_response.csv,
prediction_metrics_by_condition.csv, prediction_metrics_summary.csv (same
row structure as before: a single row, or PING's overall/single/pair_seen1/
pair_seen0 groups), and adds ``canonical_observed`` to summary.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ping.metrics import clean_json
from ping.predict import metrics_frame, summarize_metric_table

from scenario_summaries import summary_rows


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--result-dir", required=True)
    p.add_argument("--canonical-observed", required=True, help="CSV from canonical_observed.py (with .conditions.csv sidecar)")
    p.add_argument("--key-cols", default="prediction_role,combo_key")
    p.add_argument("--seed", type=int, default=0, help="RNG seed for the summary bootstrap/permutation")
    return p.parse_args()


def _group_rows(model: str, meta: pd.DataFrame, obs: np.ndarray, pred: np.ndarray, cids: list[str],
                rng, groups: list[str]) -> list[dict]:
    """Recompute one summary row per original group label. Labels are mapped
    onto prediction_conditions columns: 'overall' -> all rows; 'single' ->
    prediction_role == single; '<anything>N' (pair_seenN / drug_seenN) ->
    drug_seen_count == N (or n_heldout_components == 2-N)."""
    m = metrics_frame(cids, obs, pred, meta)
    role = meta["prediction_role"].astype(str).to_numpy() if "prediction_role" in meta.columns else np.array(["pair"] * len(meta))
    seen = pd.to_numeric(meta["drug_seen_count"], errors="coerce").to_numpy() if "drug_seen_count" in meta.columns else None
    selections = {}
    for g in groups:
        if g == "overall":
            selections[g] = np.arange(len(meta))
        elif g == "single":
            selections[g] = np.flatnonzero(role == "single")
        elif g[-1].isdigit() and seen is not None:
            selections[g] = np.flatnonzero((role != "single") & (seen == int(g[-1])))
        else:
            print(f"  [warn] cannot map summary group {g!r}; dropping it")
    return summary_rows(model, m, obs, pred, selections, rng=rng, overall=False)


def main() -> None:
    args = parse_args()
    d = Path(args.result_dir)
    keys = [k for k in args.key_cols.split(",") if k]
    meta = pd.read_csv(d / "prediction_conditions.csv")
    meta["condition_id"] = meta["condition_id"].astype(str)
    sj = d / "summary.json"
    pred = pd.read_csv(d / "predicted_response.csv", index_col=0)
    pred.index = pred.index.astype(str)
    cids = meta["condition_id"].tolist()
    pred = pred.loc[cids]

    canon = pd.read_csv(args.canonical_observed, index_col=0)
    canon.index = canon.index.astype(str)
    canon = canon[pred.columns]
    ckeys = pd.read_csv(str(args.canonical_observed) + ".conditions.csv")
    ckeys["condition_id"] = ckeys["condition_id"].astype(str)
    lookup = {tuple(str(r[k]) for k in keys): r["condition_id"] for _, r in ckeys.iterrows()}
    matched = []
    for _, r in meta.iterrows():
        key = tuple(str(r[k]) for k in keys)
        if key not in lookup:
            raise ValueError(f"no canonical row for {key} (condition {r['condition_id']!r})")
        matched.append(lookup[key])
    obs = canon.loc[matched].to_numpy(dtype=float)
    obs_df = pd.DataFrame(obs, index=cids, columns=pred.columns)
    obs_df.to_csv(d / "observed_response.csv")
    (obs_df - pred).to_csv(d / "prediction_residual_response.csv")

    rng = np.random.default_rng(args.seed)
    old_summary = pd.read_csv(d / "prediction_metrics_summary.csv")
    metrics = metrics_frame(cids, obs, pred.to_numpy(dtype=float), meta)
    metrics.to_csv(d / "prediction_metrics_by_condition.csv", index=False)
    rows: list[dict] = []
    has_model = "model" in old_summary.columns
    models = old_summary["model"].unique().tolist() if has_model else [None]
    if "group" in old_summary.columns:
        for model in models:
            pfile = "predicted_response_moment_scaled.csv" if (model or "").endswith("_moment_scaled") else "predicted_response.csv"
            p_model = pd.read_csv(d / pfile, index_col=0)
            p_model.index = p_model.index.astype(str)
            sel = old_summary["model"] == model if has_model else pd.Series(True, index=old_summary.index)
            groups = old_summary.loc[sel, "group"].astype(str).tolist()
            for row in _group_rows(model or "", meta, obs, p_model.loc[cids, pred.columns].to_numpy(dtype=float), cids, rng, groups):
                if not has_model:
                    row.pop("model", None)
                rows.append(row)
    else:
        for model in models:
            row = {"model": model, **summarize_metric_table(metrics, obs, pred.to_numpy(dtype=float), rng=rng)}
            if not has_model:
                row.pop("model")
            rows.append(row)
    pd.DataFrame(rows).to_csv(d / "prediction_metrics_summary.csv", index=False)

    summary = json.load(open(sj)) if sj.exists() else {}
    summary["canonical_observed"] = str(args.canonical_observed)
    summary["summary"] = rows
    sj.write_text(json.dumps(clean_json(summary), indent=2) + "\n")
    single = [r for r in rows if r.get("group", "overall") in ("single", "overall")][-1]
    print(f"{d.name}: rescored {len(cids)} conditions against {Path(args.canonical_observed).name}; "
          f"{single.get('group', '')} cosine={single['mean_cosine']:.3f} rrmse={single['rrmse']:.3f}")


if __name__ == "__main__":
    main()
