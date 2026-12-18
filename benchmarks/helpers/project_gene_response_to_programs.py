#!/usr/bin/env python3
"""Project a gene-space baseline's response predictions into PING's program
space for a fair, apples-to-apples comparison.

Convention (the PBMC drug-pair
benchmarks): PING always fits/predicts in its own program space, while every
other baseline (CPA/chemCPA/scGen/CellFlow/PerturbNet/CellOT/scVIDR) trains
and predicts on its own native gene-space input -- forcing a baseline to
train on PING's compressed, low-dimensional program-score matrix is
a genuinely atypical input distribution for architectures designed around
higher-dimensional, closer-to-raw gene expression, and costs
accuracy. Since cosine/relative-residual-norm are scale
-invariant but not dimensionality-invariant, comparability across methods
still requires scoring everyone in one shared space regardless of what
space they trained in.

This script decouples the two concerns: let a baseline train and predict in
its own native gene space (its normal, best-suited operating regime), then
project both its predicted and observed gene-space response deltas into
PING's program space via the same fixed linear map PING's own program
scores use (``gene_program_loadings.csv`` + ``gene_nmf_scale.csv``, both
written with every basis), and score cosine/relative-residual-norm there --
comparable to every other method's program-space numbers, without ever
having trained the baseline on program-space input.

Math: a cell's program scores are ``((x - center) / scale) @ loadings.T``
(``ping.fit.project_program_scores``; the loadings' rows are unit-norm and
disjoint). For a RESPONSE DELTA (treated mean minus matched-control mean,
which is what every baseline script's ``observed_response.csv`` /
``predicted_response.csv`` store) the centre cancels, so projection here is
``delta_scaled = delta_raw / scale`` followed by
``projected = delta_scaled @ loadings.T / sum(loadings**2, axis=1)``. The
loadings cover only the genes PING's program discovery gave weight to, so
those are the only genes a baseline's response needs to contain.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ping.fit import project_response_to_programs
from ping.metrics import clean_json
from ping.predict import metrics_frame, summarize_metric_table


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gene-response-dir", required=True,
                         help="Directory with observed_response.csv/predicted_response.csv/prediction_conditions.csv in gene space.")
    parser.add_argument("--loadings", required=True, help="gene_program_loadings.csv from ping.fit (programs x genes).")
    parser.add_argument("--scale", required=True, help="gene_nmf_scale.csv from ping.fit (per-gene scale factor).")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--method-label", default=None, help="Defaults to the gene-response-dir's basename.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--canonical-observed", default=None,
        help="Optional path to a canonical program-space observed CSV (conditions x programs) from "
             "benchmarks/helpers/canonical_observed.py. When given, the method's own observed_response.csv is "
             "NOT projected; every method is instead scored against this one shared ground truth "
             "(the method still projects its own predicted_response.csv). Eliminates per-method "
             "matched-control-draw disagreement.",
    )
    parser.add_argument(
        "--drop-conditions-not-in-canonical", action="store_true",
        help="Score only the method's conditions that --canonical-observed contains (a baseline's own condition "
             "pool can include conditions PING never modelled), instead of failing. The dropped conditions are "
             "printed and recorded in summary.json.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    gene_dir = Path(args.gene_response_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    # Default label: the run's path below the results root, e.g. <method>/seed2 -> "<method>_seed2".
    resolved = gene_dir.resolve()
    depth = next((i for i, part in enumerate(reversed(resolved.parts[-2:])) if part.startswith("seed")), -1)
    method_label = args.method_label or "_".join(resolved.parts[-(depth + 2):])

    loadings = pd.read_csv(args.loadings, index_col=0)
    scale = pd.read_csv(args.scale, index_col=0)["scale"]

    observed_gene = pd.read_csv(gene_dir / "observed_response.csv", index_col=0)
    predicted_gene = pd.read_csv(gene_dir / "predicted_response.csv", index_col=0)
    conditions_path = gene_dir / "prediction_conditions.csv"
    if conditions_path.exists():
        metadata = pd.read_csv(conditions_path)
        condition_ids = metadata["condition_id"].astype(str).tolist()
    else:
        # Some benchmark scripts (e.g. Norman's CIPHER/scGen baselines) don't
        # write a separate prediction_conditions.csv -- observed_response.csv's
        # own row index already IS the condition id list in that case.
        condition_ids = observed_gene.index.astype(str).tolist()
        metadata = pd.DataFrame({"condition_id": condition_ids})
    canonical = pd.read_csv(args.canonical_observed, index_col=0) if args.canonical_observed else None
    dropped: list[str] = []
    if canonical is not None and args.drop_conditions_not_in_canonical:
        dropped = [c for c in condition_ids if c not in canonical.index]
        if dropped:
            print(f"  dropping {len(dropped)} condition(s) absent from --canonical-observed: {dropped}")
        condition_ids = [c for c in condition_ids if c in canonical.index]
        metadata = metadata[metadata["condition_id"].astype(str).isin(condition_ids)].reset_index(drop=True)
    observed_gene = observed_gene.loc[condition_ids]
    predicted_gene = predicted_gene.loc[condition_ids]

    predicted_proj = project_response_to_programs(predicted_gene, loadings, scale)
    if canonical is not None:
        missing_conds = [c for c in condition_ids if c not in canonical.index]
        if missing_conds:
            raise ValueError(
                f"--canonical-observed {args.canonical_observed} is missing {len(missing_conds)} of this "
                f"method's conditions, e.g. {missing_conds[:5]}"
            )
        observed_proj = canonical.loc[condition_ids, predicted_proj.columns].astype(float)
    else:
        observed_proj = project_response_to_programs(observed_gene, loadings, scale)

    observed_proj.to_csv(out / "observed_response.csv")
    predicted_proj.to_csv(out / "predicted_response.csv")
    metadata.to_csv(out / "prediction_conditions.csv", index=False)

    observed = observed_proj.to_numpy(dtype=float)
    predicted = predicted_proj.to_numpy(dtype=float)
    metrics = metrics_frame(condition_ids, observed, predicted, metadata)
    metrics.to_csv(out / "prediction_metrics_by_condition.csv", index=False)

    summary_row = {"model": f"{method_label}_geneinput_projected_to_programs",
                    **summarize_metric_table(metrics, observed, predicted, rng=rng)}
    pd.DataFrame([summary_row]).to_csv(out / "prediction_metrics_summary.csv", index=False)

    # Carry the source training run's wall-clock time forward -- the
    # projection step itself takes negligible time, and paper_figures.py's
    # timing panel (_load_timing) reads "elapsed_seconds" from each method's
    # own directory's summary.json, so without this every gene-space-trained-
    # then-projected baseline would silently drop out of the timing panel.
    elapsed_seconds = None
    source_summary_path = gene_dir / "summary.json"
    if source_summary_path.exists():
        with open(source_summary_path) as f:
            source_summary = json.load(f)
        elapsed_seconds = source_summary.get("elapsed_seconds")

    run_summary = {
        "gene_response_dir": str(gene_dir),
        "loadings": args.loadings,
        "scale": args.scale,
        "output_dir": str(out),
        "n_genes_projected": int(loadings.shape[1]),
        "n_programs": int(loadings.shape[0]),
        "n_conditions_scored": len(condition_ids),
        "canonical_observed": args.canonical_observed,
        "dropped_conditions_not_in_canonical": dropped,
        "summary": [summary_row],
    }
    if elapsed_seconds is not None:
        run_summary["elapsed_seconds"] = elapsed_seconds
    (out / "summary.json").write_text(json.dumps(clean_json(run_summary), indent=2) + "\n")
    print(json.dumps(clean_json(run_summary), indent=2))


if __name__ == "__main__":
    main()
