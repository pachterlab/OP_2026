#!/usr/bin/env python3
"""Train and score AttentionPert (Bai et al. 2024) on the Norman benchmark,
on the exact same GEARS simulation split as PING/GEARS/CIPHER/scGen/
scFoundation-GEARS.

Split provenance (read this before changing --seed/--train-gene-set-size):
AttentionPert vendors its own copy of GEARS's DataSplitter (attnpert/
data_utils.py) but reuses GEARS's own on-disk split-cache convention
verbatim: ``<adata-root>/<dataset-name>/splits/<dataset-name>_simulation_
<seed>_<train-gene-set-size>.pkl``. Since vanilla GEARS's own runs
(run_gears_norman_local.py / run_gears_norman_ping.py) already populated
that exact cache for seeds 1/2/3 at train_gene_set_size=0.75 by calling the
*same* DataSplitter on the *same* adata, AttentionPert's own
``prepare_split()`` finds and loads that literal file -- no independent
recomputation happens, so this is not a "shared seed integer" coincidence
but a shared *file*: AttentionPert's post-``prepare_split()``
``set2conditions`` matches the canonical ``gears_split_conditions.csv``
(from ``results/norman_gears_local_geo/seed{s}/``) on all 234 conditions.

This script still verifies that match at runtime (``--split-conditions-
csv``) rather than trusting the cache-file mechanism silently -- if the
cache is ever missing (e.g. a new seed vanilla GEARS hasn't run yet) or its
content ever drifts from the canonical split for any reason, this is a hard
error, not a silent divergence.

Requires a prebuilt gene2vec.npy (see prepare_attentionpert_gene2vec.py) --
AttentionPert's default ablation setting hard-requires gene2vec embeddings,
not exposed as an optional CLI flag upstream.

Output (matches the CIPHER/scGen "gene-space baseline" contract so it slots
into stratify_unseen_gene_combo_seen.py and paper_figures.py):
  observed_response.csv / predicted_response.csv   (control-relative, gene-space)
  prediction_metrics_by_condition.csv / prediction_metrics_summary.csv
  observed_mean_expression.csv / predicted_mean_expression.csv  (raw, GEARS-style)
  gears_split_conditions.csv                        (copy of the canonical split, for evaluate_gears_ping_metrics.py)
  timing.json / summary.json

Usage:
  conda activate attentionpert
  python benchmarks/norman/run_attentionpert_norman_ping.py \\
      --attentionpert-repo external/AttentionPert \\
      --split-conditions-csv results/norman_gears_local_geo/seed1/gears_split_conditions.csv \\
      --seed 1 --output-dir results/norman_attentionpert_geo/seed1
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Compat shim for a third-party repo assuming an older dependency API than
# what's installed (as patch_scvidr_compat.py does for scVIDR):
# AttentionPert's ATTNPERT_RECORD_TRAIN.__init__ (attnpert/attnpert.py) does
# ``self.adata.X[self.adata.obs.condition == 'ctrl']`` -- indexing a scipy
# sparse matrix with a raw boolean pandas Series. scipy's sparse
# ``__getitem__`` internally calls ``.nonzero()`` on that boolean mask, which
# pandas Series does not have in the pandas version this env installs.
# Restores the missing method rather than editing the vendored AttentionPert
# source (which would drift from upstream) or scipy/pandas themselves.
if not hasattr(pd.Series, "nonzero"):
    pd.Series.nonzero = lambda self: np.asarray(self).nonzero()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--attentionpert-repo", required=True, help="Path to a cloned BaiDing1234/AttentionPert checkout.")
    p.add_argument("--adata-root", default="data/geo_norman_gears")
    p.add_argument("--dataset-name", default="norman")
    p.add_argument("--gene2vec-file", default=None,
                   help="Defaults to <adata-root>/<dataset-name>/gene2vec.npy (see prepare_attentionpert_gene2vec.py)")
    p.add_argument(
        "--split-conditions-csv", required=True,
        help="Canonical GEARS split (split,condition,n_perturbed_genes columns) to verify against -- "
             "e.g. results/norman_gears_local_geo/seed{seed}/gears_split_conditions.csv. Required, not "
             "optional: this script refuses to run if the loaded split cache doesn't match it exactly.",
    )
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--train-gene-set-size", type=float, default=0.75,
                   help="Must match the canonical split's own value (0.75 for every existing Norman seed) -- "
                        "this is part of the cache-file name AttentionPert looks up, so a mismatch here "
                        "would make it (harmlessly) recompute its own split instead of finding the canonical one.")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--beta", type=float, default=5e-2, help="non_add_beta, matches upstream run_attnpert.py default.")
    p.add_argument("--device", default="cuda")
    p.add_argument("--output-dir", required=True)
    p.add_argument(
        "--ctrl-mean-cache", default="data/geo_norman_ctrl_mean.csv",
        help="Passed through to evaluate_gears_ping_metrics.py -- shared cache, dataset-specific.",
    )
    p.add_argument(
        "--metrics-python", default=sys.executable,
        help=(
            "Interpreter used for the final evaluate_gears_ping_metrics.py call, which needs the 'ping' "
            "package. Defaults to this script's own interpreter; an attentionpert-only env has no 'ping', "
            "so pass e.g. ~/miniconda3/envs/ping/bin/python."
        ),
    )
    return p.parse_args()


def verify_split_matches_canonical(set2conditions: dict[str, list], split_conditions_csv: str) -> None:
    """Hard-fail if AttentionPert's loaded split cache disagrees with the
    canonical GEARS split in any way -- see module docstring. A shared seed
    integer does not guarantee a shared split, so the check is applied even
    though the mechanism here (a literally-shared cache file) makes silent
    divergence very unlikely -- cheap to check, expensive to be wrong about."""
    attnpert_split: dict[str, str] = {}
    for split_name, conditions in set2conditions.items():
        for condition in conditions:
            attnpert_split[str(condition)] = split_name

    canonical = pd.read_csv(split_conditions_csv)
    canonical_map = dict(zip(canonical["condition"].astype(str), canonical["split"].astype(str)))

    mismatches = [c for c in canonical_map if attnpert_split.get(c) != canonical_map[c]]
    missing = [c for c in canonical_map if c not in attnpert_split]
    extra = [c for c in attnpert_split if c not in canonical_map]
    if mismatches or missing or extra:
        raise RuntimeError(
            "AttentionPert's loaded split does not match the canonical GEARS split "
            f"({split_conditions_csv}): {len(mismatches)} mismatched, {len(missing)} missing "
            f"from AttentionPert, {len(extra)} extra in AttentionPert. Examples -- "
            f"mismatched: {mismatches[:5]}, missing: {missing[:5]}, extra: {extra[:5]}. "
            "This means the on-disk split cache AttentionPert found was NOT the canonical "
            "one (e.g. built with a different seed/train_gene_set_size, or from a "
            "different condition pool) -- do not proceed without resolving this."
        )
    print(f"  Split verified: {len(canonical_map)}/{len(canonical_map)} conditions match the canonical "
          f"GEARS split exactly ({split_conditions_csv}).")


def save_condition_means(test_res: dict, gene_names: list[str], output_dir: Path) -> None:
    """Mirrors run_gears_norman_local.py's own helper of the same name exactly,
    so downstream tooling (evaluate_gears_ping_metrics.py) sees an identical
    file shape regardless of which GEARS-family method produced it.

    ``gene_names`` must be ``real_gene_names`` (real_num_genes columns), NOT
    the possibly-longer ``gene_names``/``gene_list`` (num_genes columns) --
    attnpert.inference.evaluate() truncates pred/truth to
    ``[:, :real_num_genes]`` (dropping any perturbation-only "genes" the
    graph augments beyond the real expression panel), so labeling with the
    untruncated gene list would silently misalign or shape-mismatch columns
    whenever num_genes != real_num_genes."""
    rows_pred, rows_truth, condition_order = [], [], []
    for condition in sorted(np.unique(test_res["pert_cat"]).astype(str)):
        idx = np.flatnonzero(test_res["pert_cat"].astype(str) == condition)
        condition_order.append(condition)
        rows_pred.append(np.asarray(test_res["pred"][idx]).mean(axis=0))
        rows_truth.append(np.asarray(test_res["truth"][idx]).mean(axis=0))
    pd.DataFrame(rows_pred, index=condition_order, columns=gene_names).to_csv(output_dir / "predicted_mean_expression.csv")
    pd.DataFrame(rows_truth, index=condition_order, columns=gene_names).to_csv(output_dir / "observed_mean_expression.csv")


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(Path(args.attentionpert_repo).resolve()))
    from attnpert import PertData
    from attnpert.attnpert import ATTNPERT_RECORD_TRAIN
    from attnpert.inference import evaluate
    from attnpert.model import PL_PW_non_add_Model

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    adata_root = Path(args.adata_root)
    gene2vec_file = Path(args.gene2vec_file) if args.gene2vec_file else adata_root / args.dataset_name / "gene2vec.npy"
    if not gene2vec_file.exists():
        raise FileNotFoundError(
            f"{gene2vec_file} not found -- run prepare_attentionpert_gene2vec.py first "
            "(AttentionPert's default model config hard-requires gene2vec embeddings)."
        )

    started = time.time()
    print(f"Loading PertData({adata_root}) / {args.dataset_name} ...")
    pert_data = PertData(str(adata_root))
    pert_data.load(data_path=str(adata_root / args.dataset_name))
    pert_data.prepare_split(split="simulation", seed=args.seed, train_gene_set_size=args.train_gene_set_size)
    verify_split_matches_canonical(pert_data.set2conditions, args.split_conditions_csv)
    pert_data.get_dataloader(batch_size=args.batch_size, test_batch_size=args.batch_size)

    default_setting = {
        "gene2vec_args": {"gene2vec_file": str(gene2vec_file)},
        "pert_local_min_weight": 0.75,
        "pert_local_conv_K": 1,
        "pert_weight_heads": 2,
        "pert_weight_head_dim": 64,
        "pert_weight_act": "softmax",
        "non_add_beta": args.beta,
        "record_pred": False,
    }
    exp_name = f"attnpert_norman_seed{args.seed}"
    print(f"Initializing AttentionPert model ({exp_name}) ...")
    model = ATTNPERT_RECORD_TRAIN(pert_data, device=args.device, weight_bias_track=False,
                                   proj_name="attnpert", exp_name=exp_name)
    model.model_initialize(hidden_size=64, model_class=PL_PW_non_add_Model, exp_name=exp_name, **default_setting)

    print(f"Training for {args.epochs} epochs ...")
    t_train = time.time()
    model.train(epochs=args.epochs, valid_every=1)
    train_seconds = time.time() - t_train

    # best_model is only ever set as an attribute inside train() (and only if
    # at least one validation pass improved on np.inf, which happens on
    # epoch 1 with the default valid_every=1) -- guard with getattr rather
    # than assuming the attribute exists at all.
    best_model = getattr(model, "best_model", None) or model.model
    print("Evaluating on test split ...")
    test_res = evaluate(pert_data.dataloader["test_loader"], best_model, model.config["uncertainty"],
                         args.device, real_num_genes=model.real_num_genes)

    real_gene_names = (
        list(pert_data.real_gene_names) if hasattr(pert_data, "real_gene_names") else list(pert_data.gene_names)
    )
    if len(real_gene_names) != model.real_num_genes:
        raise RuntimeError(
            f"real_gene_names length ({len(real_gene_names)}) != model.real_num_genes "
            f"({model.real_num_genes}) -- evaluate()'s truncated pred/truth arrays would "
            "silently mislabel columns; investigate before trusting any output here."
        )
    save_condition_means(test_res, real_gene_names, output_dir)

    # Copy the canonical split (not AttentionPert's own re-derived one --
    # already verified identical above, but the canonical file is the one
    # every other method's downstream tooling points at) so
    # evaluate_gears_ping_metrics.py can read it from this directory.
    shutil.copy(args.split_conditions_csv, output_dir / "gears_split_conditions.csv")

    elapsed = time.time() - started
    with open(output_dir / "timing.json", "w") as handle:
        json.dump({"wall_seconds": elapsed, "train_seconds": train_seconds}, handle)

    summary = {
        "method": "AttentionPert (Bai et al. 2024)",
        "adata_root": str(adata_root),
        "dataset_name": args.dataset_name,
        "gene2vec_file": str(gene2vec_file),
        "split": "GEARS simulation",
        "split_source": "shared on-disk cache with vanilla GEARS, verified against " + args.split_conditions_csv,
        "seed": args.seed,
        "train_gene_set_size": args.train_gene_set_size,
        "epochs": args.epochs,
        "beta": args.beta,
        "device": args.device,
        "elapsed_seconds": round(elapsed, 1),
        "train_seconds": round(train_seconds, 1),
        "n_test_conditions": len(np.unique(test_res["pert_cat"])),
    }
    with open(output_dir / "summary.json", "w") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))

    print("Converting to control-relative response + PING-compatible metrics ...")
    subprocess.run(
        [
            args.metrics_python,
            str(Path(__file__).with_name("evaluate_gears_ping_metrics.py")),
            "--gears-dir", str(output_dir),
            "--adata", str(adata_root / args.dataset_name / "perturb_processed.h5ad"),
            "--ctrl-mean-cache", args.ctrl_mean_cache,
            "--model-label", "attentionpert",
            "--target-label", "gene_space",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
