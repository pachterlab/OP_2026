#!/usr/bin/env python3
"""Score an already-computed pair of control-relative observed/predicted
response CSVs (condition x gene/program, index = condition id) using the
project's canonical metrics_frame/summarize_metric_table.

Distinct from evaluate_gears_ping_metrics.py, which instead takes RAW
per-condition mean EXPRESSION (not yet control-relative) and does its own
ctrl-mean subtraction -- use that one for a GEARS-style raw-mean-expression
output, this one when a method already produces control-relative deltas
directly (e.g. an average-treatment-effect-style API), so as not to
double-subtract a control mean that's already baked in.

Written for run_samsvae_norman_ping.py, which must run its own scoring step
in a separate conda env from the one that trained the model (samsvae
is pinned to Python 3.9, incompatible with the 'ping' package's >=3.10
requirement) -- kept generic since any future baseline in the same
situation (writes response CSVs directly, then hands off to a ping-capable
env) can reuse it as-is.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ping.predict.reporting import metrics_frame, summarize_metric_table


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--observed-response", required=True)
    p.add_argument("--predicted-response", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model-label", default="model")
    p.add_argument("--target-label", default="gene_space")
    p.add_argument("--extra-metadata-csv", default=None,
                   help="Optional CSV indexed by condition id with extra columns to carry through "
                        "into prediction_metrics_by_condition.csv (e.g. n_perturbed_genes, drug_a).")
    p.add_argument("--seed", type=int, default=0, help="RNG seed for bootstrap CI / permutation p-value.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    obs_df = pd.read_csv(args.observed_response, index_col=0)
    pred_df = pd.read_csv(args.predicted_response, index_col=0).reindex(index=obs_df.index, columns=obs_df.columns)
    conditions = list(obs_df.index)
    observed = obs_df.to_numpy(dtype=float)
    predicted = pred_df.to_numpy(dtype=float)

    extra = None
    if args.extra_metadata_csv:
        extra = pd.read_csv(args.extra_metadata_csv, index_col=0).reindex(conditions).reset_index()
        extra = extra.rename(columns={extra.columns[0]: "condition_id"})

    by_condition = metrics_frame(conditions, observed, predicted, extra_columns=extra)
    by_condition.insert(0, "target", args.target_label)
    by_condition.insert(0, "model", args.model_label)
    by_condition.to_csv(out / "prediction_metrics_by_condition.csv", index=False)

    summary = summarize_metric_table(by_condition, observed, predicted, rng=rng)
    summary["model"] = args.model_label
    summary["target"] = args.target_label
    summary["stratum"] = "all"
    pd.DataFrame([summary]).to_csv(out / "prediction_metrics_summary.csv", index=False)

    print(f"Wrote {len(by_condition)} conditions -> {out / 'prediction_metrics_by_condition.csv'}")
    print(f"  mean_cosine={summary['mean_cosine']:.4f}  rrmse={summary['rrmse']:.4f}  global_r2={summary['global_r2']:.4f}")


if __name__ == "__main__":
    main()
