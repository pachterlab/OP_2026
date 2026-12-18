#!/usr/bin/env python3
"""Train and score Scouter (Zhu & Zou, Nat. Comput. Sci. 2025) on the Norman
benchmark, on the exact same GEARS simulation split as PING/GEARS/CIPHER/
scGen/scFoundation-GEARS/AttentionPert.

Split provenance (read this before changing --seed):
Scouter is NOT GEARS-family code (no shared DataSplitter/PertData lineage,
unlike AttentionPert) -- it has its own from-scratch
``ScouterData.split_Train_Val_Test(test_conds=..., val_conds=..., seed=...)``.
Per its source (scouter/_utils.py's split_TrainVal), when
``test_conds``/``val_conds`` are given explicitly (not
None), they are used as the *exact* held-out sets -- ``val_conds =
list(val_conds_include) + ['ctrl']; train_conds = setdiff(all_conds,
val_conds) + ['ctrl']`` -- with no random supplementation at all. This
script always passes the canonical GEARS test/val condition lists loaded
from --split-conditions-csv, so Scouter's train/val/test partition is
condition-for-condition identical to every other method's, not merely
"same seed" (the seed argument only affects an internal np.random.seed call
in the *unused* random-assignment branch when conds are None; it is passed
through anyway but has no effect here).

IMPORTANT condition-coverage caveat (this is real and expected, not a bug):
Scouter's own ScouterData.setup_ad() drops any condition whose perturbed
gene(s) lack an entry in the embedding matrix (--embedding-pickle) BEFORE
the split ever happens. So Scouter's usable condition pool can be a strict
subset of the canonical 234 -- this script intersects the canonical test/val
lists with whatever survives setup_ad() and reports exactly how many
canonical conditions were dropped and why, rather than silently scoring a
smaller set with no explanation.

Output (matches the CIPHER/scGen/AttentionPert "gene-space baseline"
contract -- observed/predicted_mean_expression.csv are on the FULL gene
panel; setup_ad() only ever drops conditions, never gene/expression columns,
so evaluate_gears_ping_metrics.py's ctrl-mean cache is reused unmodified):
  observed_response.csv / predicted_response.csv   (control-relative, gene-space)
  prediction_metrics_by_condition.csv / prediction_metrics_summary.csv
  observed_mean_expression.csv / predicted_mean_expression.csv  (raw)
  gears_split_conditions.csv   (copy of the canonical split)
  timing.json / summary.json

Usage:
  conda activate scouter
  python benchmarks/norman/run_scouter_norman_ping.py \\
      --adata data/geo_norman_gears/norman/perturb_processed.h5ad \\
      --embedding-pickle data/scouter_embd/GenePT_gene_embedding_ada_text.pickle \\
      --split-conditions-csv results/norman_gears_local_geo/seed1/gears_split_conditions.csv \\
      --seed 1 --output-dir results/norman_scouter_geo/seed1
"""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from sparse_utils import logcp10k  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--adata", default="data/geo_norman_gears/norman/perturb_processed.h5ad")
    p.add_argument("--embedding-pickle", required=True,
                   help="Path to a gene-symbol -> vector pickle (GenePT_V1/V2 or scELMo format: "
                        "dict[str, np.ndarray] or a DataFrame already indexed by gene symbol).")
    p.add_argument(
        "--split-conditions-csv", required=True,
        help="Canonical GEARS split (split,condition,n_perturbed_genes columns), e.g. "
             "results/norman_gears_local_geo/seed{seed}/gears_split_conditions.csv. Required: this "
             "script builds Scouter's train/val/test sets directly from this file's condition lists.",
    )
    p.add_argument("--gene-name-col", default="gene_name", help="adata.var column holding gene symbols.")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--val-fraction-of-nontest", type=float, default=None,
                   help="Unused when --split-conditions-csv has no separate val rows for this dataset "
                        "(Norman's canonical split already has its own val set) -- kept only for a future "
                        "dataset whose canonical split doesn't carry a val partition.")
    p.add_argument("--n-epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--n-pred", type=int, default=500, help="Control cells sampled per test condition at eval time.")
    p.add_argument(
        "--pred-chunk-size", type=int, default=20,
        help="How many test conditions to pass to model.pred() per call. Scouter's own pred() builds one "
             "dense (conditions x n_pred, n_genes) tensor per call with no internal batching -- fine on CPU's "
             "RAM but can OOM an 8GB GPU once conditions x n_pred exceeds a few thousand rows on the full "
             "gene panel. 20 conditions x the default 500 draws stays well under an 8GB budget; raise only "
             "on a GPU with more VRAM.",
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--output-dir", required=True)
    p.add_argument(
        "--ctrl-mean-cache", default="data/geo_norman_ctrl_mean_logcp10k.csv",
        help="Deliberately a DIFFERENT path from vanilla GEARS/AttentionPert's "
             "data/geo_norman_ctrl_mean.csv -- this script normalizes to logcp10k (unlike GEARS-family "
             "methods, which trust the file's own baked-in .X), so the cached ctrl mean is a different "
             "quantity and must not share a cache file with the 'none'-normalization methods.",
    )
    p.add_argument(
        "--metrics-python", default=sys.executable,
        help="Interpreter used for the final evaluate_gears_ping_metrics.py call, which needs the "
             "'ping' package -- defaults to this script's own interpreter, but a scouter-only env "
             "won't have 'ping' installed, so pass e.g. ~/miniconda3/envs/ping/bin/python explicitly "
             "(mirrors this project's existing pattern of a training stage and a metrics stage "
             "sometimes running in different conda envs).",
    )
    return p.parse_args()


def load_embedding(path: str) -> pd.DataFrame:
    with open(path, "rb") as handle:
        obj = pickle.load(handle)
    if isinstance(obj, pd.DataFrame):
        embd = obj
    elif isinstance(obj, dict):
        embd = pd.DataFrame.from_dict(obj, orient="index")
    else:
        raise TypeError(f"Unrecognized embedding pickle type: {type(obj)}")
    # GenePT/scELMo publish upper-case gene symbols; upper-case our own side
    # too when matching (done by the caller) rather than assuming case
    # already agrees. Preserve a literal 'ctrl' key (if present) through the
    # uppercasing rather than folding it into 'CTRL' -- ScouterData.setup_ad
    # requires the exact string 'ctrl' as a matched "gene" (it treats
    # 'GENE+ctrl' conditions as needing an embedding row for both sides,
    # including the ctrl placeholder half), and adata.obs['condition']
    # values are literal lower-case 'ctrl', so a 'CTRL' row would not match.
    is_ctrl = embd.index.astype(str) == "ctrl"
    upper_index = embd.index.astype(str).str.upper()
    embd.index = np.where(is_ctrl, "ctrl", upper_index)
    embd = embd[~embd.index.duplicated(keep="first")]
    if "ctrl" not in embd.index:
        # Not present in either published GenePT/scELMo pickle checked while
        # building this integration (verify against whichever file is
        # actually used -- this is a defensive fallback, not a confirmed
        # upstream convention). A zero vector is the natural "no gene"
        # placeholder and matches the additive-embedding spirit of the rest
        # of Scouter's design (single-gene conditions are modeled as
        # gene_embedding + ctrl_embedding).
        print("  'ctrl' not found in embedding matrix -- adding a zero-vector placeholder row "
              "(ScouterData.setup_ad requires one).")
        embd.loc["ctrl"] = np.zeros(embd.shape[1])
    return embd


def verify_split_matches_canonical(
    train_conds: list, val_conds: list, test_conds: list, expected_test: set[str], expected_val: set[str]
) -> None:
    actual_test = set(map(str, test_conds)) - {"ctrl"}
    actual_val = set(map(str, val_conds)) - {"ctrl"}
    if actual_test != expected_test:
        raise RuntimeError(
            f"Scouter's test_conds does not match the canonical (filtered) test set exactly: "
            f"missing={sorted(expected_test - actual_test)[:5]}, extra={sorted(actual_test - expected_test)[:5]}"
        )
    if actual_val != expected_val:
        raise RuntimeError(
            f"Scouter's val_conds does not match the canonical (filtered) val set exactly: "
            f"missing={sorted(expected_val - actual_val)[:5]}, extra={sorted(actual_val - expected_val)[:5]}"
        )
    print(f"  Split verified: {len(actual_test)} test + {len(actual_val)} val conditions "
          f"match the canonical (embedding-coverage-filtered) split exactly.")


def main() -> None:
    args = parse_args()
    from scouter import Scouter, ScouterData

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    print(f"Loading {args.adata} ...")
    adata = sc.read_h5ad(args.adata)
    if "counts" not in adata.layers:
        raise ValueError("Scouter benchmark requires adata.layers['counts'] (raw integer counts).")
    print(f"  Applying log1p(CP10K) normalization to raw counts ({adata.shape}) ...")
    adata.X = logcp10k(adata.layers["counts"])

    gene_symbols_upper = adata.var[args.gene_name_col].astype(str).str.upper()
    adata.var["_scouter_gene_symbol_upper"] = gene_symbols_upper.to_numpy()

    print(f"Loading embedding matrix {args.embedding_pickle} ...")
    embd = load_embedding(args.embedding_pickle)
    print(f"  {embd.shape[0]} embedded genes, dim={embd.shape[1]}")

    pert_data = ScouterData(adata, embd, key_label="condition", key_var_genename="_scouter_gene_symbol_upper")
    pert_data.setup_ad(key_embd_index="embd_index")
    surviving_conditions = set(pert_data.adata.obs["condition"].astype(str).unique())
    print(f"  {len(surviving_conditions)} conditions survive embedding-coverage filtering "
          f"(of the full dataset's conditions)")

    canonical = pd.read_csv(args.split_conditions_csv)
    canonical_map = dict(zip(canonical["condition"].astype(str), canonical["split"].astype(str)))
    dropped_by_split: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for cond, split in canonical_map.items():
        if cond != "ctrl" and cond not in surviving_conditions and split in dropped_by_split:
            dropped_by_split[split].append(cond)
    n_dropped = sum(len(v) for v in dropped_by_split.values())
    if n_dropped:
        print(f"  {n_dropped} canonical conditions dropped for missing gene-embedding coverage "
              f"(train={len(dropped_by_split['train'])}, val={len(dropped_by_split['val'])}, "
              f"test={len(dropped_by_split['test'])}); examples: "
              f"{(dropped_by_split['test'] or dropped_by_split['val'] or dropped_by_split['train'])[:5]}")

    expected_test = {c for c, s in canonical_map.items() if s == "test" and c in surviving_conditions}
    expected_val = {c for c, s in canonical_map.items() if s == "val" and c in surviving_conditions}

    pert_data.gene_ranks()
    pert_data.get_dropout_non_zero_genes()
    pert_data.split_Train_Val_Test(
        val_conds=sorted(expected_val), test_conds=sorted(expected_test), if_test=True, seed=args.seed,
    )
    verify_split_matches_canonical(pert_data.train_conds, pert_data.val_conds, pert_data.test_conds,
                                    expected_test, expected_val)

    model = Scouter(pert_data, device=args.device)
    model.model_init()
    print(f"Training for up to {args.n_epochs} epochs (patience={args.patience}) ...")
    t_train = time.time()
    model.train(batch_size=args.batch_size, n_epochs=args.n_epochs, patience=args.patience)
    train_seconds = time.time() - t_train

    print(f"Evaluating on {len(expected_test)} test conditions ({args.n_pred} control draws each) ...")
    test_conditions = sorted(expected_test)
    # scouter.Scouter.pred() builds ONE dense tensor for every condition x
    # n_pred draws at once (`all_pairs = pert_list * n_pred`, then a single
    # `.to(self.device)` call) with no internal batching
    # (scouter/Scouter.py). On the full 33,694-gene panel this fits in CPU
    # RAM but OOMs an 8GB GPU well before all test conditions fit in one
    # call (107 conditions x 500 draws need 6.72 GiB against a 3070's
    # 7.79 GiB total). Chunk the condition list ourselves from outside
    # rather than patching the installed package -- pred()'s return is a
    # plain dict keyed by condition name, so chunks merge trivially with no
    # change to any downstream code. A different seed per chunk (rather
    # than reusing args.seed for every chunk, which would reset the same
    # np.random.seed() call at the top of each pred() invocation and
    # produce a needlessly repeated control-draw pattern across chunks) --
    # still fully reproducible, just not bit-identical to a hypothetical
    # unchunked run, which is disclosed here rather than silently absorbed.
    predictions: dict[str, np.ndarray] = {}
    chunk_size = args.pred_chunk_size
    for chunk_start in range(0, len(test_conditions), chunk_size):
        chunk = test_conditions[chunk_start:chunk_start + chunk_size]
        chunk_seed = args.seed * 1000 + (chunk_start // chunk_size)
        predictions.update(model.pred(chunk, n_pred=args.n_pred, seed=chunk_seed))

    gene_names = list(pert_data.adata.var_names)
    rows_pred, rows_truth = [], []
    for condition in test_conditions:
        rows_pred.append(predictions[condition].mean(axis=0))
        obs_mask = (pert_data.test_adata.obs["condition"].astype(str) == condition).to_numpy()
        obs_X = pert_data.test_adata.X[obs_mask]
        obs_X = obs_X.toarray() if hasattr(obs_X, "toarray") else np.asarray(obs_X)
        rows_truth.append(obs_X.mean(axis=0))

    pd.DataFrame(rows_pred, index=test_conditions, columns=gene_names).to_csv(output_dir / "predicted_mean_expression.csv")
    pd.DataFrame(rows_truth, index=test_conditions, columns=gene_names).to_csv(output_dir / "observed_mean_expression.csv")
    shutil.copy(args.split_conditions_csv, output_dir / "gears_split_conditions.csv")

    elapsed = time.time() - started
    with open(output_dir / "timing.json", "w") as handle:
        json.dump({"wall_seconds": elapsed, "train_seconds": train_seconds}, handle)

    summary = {
        "method": "Scouter (Zhu & Zou 2025)",
        "adata": args.adata,
        "embedding_pickle": args.embedding_pickle,
        "split": "GEARS simulation (canonical), filtered to embedding-coverage-surviving conditions",
        "split_source": args.split_conditions_csv,
        "n_conditions_dropped_missing_embedding": n_dropped,
        "seed": args.seed,
        "n_epochs_requested": args.n_epochs,
        "patience": args.patience,
        "n_pred": args.n_pred,
        "device": args.device,
        "elapsed_seconds": round(elapsed, 1),
        "train_seconds": round(train_seconds, 1),
        "n_test_conditions": len(test_conditions),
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
            "--adata", args.adata,
            "--ctrl-mean-cache", args.ctrl_mean_cache,
            "--model-label", "scouter",
            "--target-label", "gene_space",
            "--normalization", "logcp10k",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
