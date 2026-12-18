#!/usr/bin/env python3
"""Train and score GEARS locally on the Norman simulation split."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gears import GEARS, PertData
from gears.inference import compute_metrics, deeper_analysis, evaluate, non_dropout_analysis


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run local GEARS on the Norman benchmark.")
    parser.add_argument("--data-root", default="data/gears_norman_download")
    parser.add_argument("--dataset-name", default="norman")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--train-gene-set-size", type=float, default=0.75)
    parser.add_argument("--combo-seen2-train-frac", type=float, default=0.75)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--num-go-gnn-layers", type=int, default=1)
    parser.add_argument("--num-gene-gnn-layers", type=int, default=1)
    parser.add_argument("--decoder-hidden-size", type=int, default=16)
    parser.add_argument("--num-similar-genes-go-graph", type=int, default=20)
    parser.add_argument("--num-similar-genes-co-express-graph", type=int, default=20)
    parser.add_argument("--coexpress-threshold", type=float, default=0.4)
    parser.add_argument(
        "--num-threads", type=int, default=None,
        help=(
            "Cap PyTorch's own intra-op/inter-op thread pools (torch.set_num_threads/"
            "set_num_interop_threads) -- NOT the same as OMP_NUM_THREADS/MKL_NUM_THREADS/"
            "OPENBLAS_NUM_THREADS, which only govern NumPy/SciPy's BLAS backend. PyTorch "
            "has its own native thread pool that ignores those env vars entirely and "
            "defaults to sizing itself for the whole machine, so setting only the BLAS "
            "env vars before launching multiple concurrent CPU jobs does not actually cap "
            "them (confirmed directly: 6 concurrent jobs each launched with "
            "OMP_NUM_THREADS=6 etc. still ran with 38-41 live threads apiece per `ps -o "
            "nlwp`). Defaults to $OMP_NUM_THREADS if set (matching the same budget already "
            "used for the BLAS env vars at launch), else leaves PyTorch's own default alone."
        ),
    )
    return parser.parse_args()


def set_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_mean(values: list[float]) -> float:
    if not values:
        return float("nan")
    return float(np.mean(values))


def subgroup_summary(per_condition: dict[str, dict[str, float]], subgroup: dict[str, list[str]]) -> pd.DataFrame:
    rows = []
    for subgroup_name, conditions in subgroup.items():
        metric_names = sorted({metric for condition in conditions for metric in per_condition.get(condition, {})})
        row: dict[str, float | int | str] = {
            "subgroup": subgroup_name,
            "n_conditions": int(len(conditions)),
        }
        for metric in metric_names:
            row[metric] = safe_mean([per_condition[condition][metric] for condition in conditions if metric in per_condition.get(condition, {})])
        rows.append(row)
    return pd.DataFrame(rows)


def save_condition_means(test_res: dict, gene_names: list[str], output_dir: Path) -> None:
    rows_pred = []
    rows_truth = []
    condition_order = []
    for condition in sorted(np.unique(test_res["pert_cat"]).astype(str)):
        idx = np.flatnonzero(test_res["pert_cat"].astype(str) == condition)
        condition_order.append(condition)
        rows_pred.append(np.asarray(test_res["pred"][idx]).mean(axis=0))
        rows_truth.append(np.asarray(test_res["truth"][idx]).mean(axis=0))
    pd.DataFrame(rows_pred, index=condition_order, columns=gene_names).to_csv(output_dir / "predicted_mean_expression.csv")
    pd.DataFrame(rows_truth, index=condition_order, columns=gene_names).to_csv(output_dir / "observed_mean_expression.csv")


def main() -> None:
    args = parse_args()

    # Must happen before any torch work starts (set_num_interop_threads can
    # only be called once, before the interop thread pool is first used) --
    # see the --num-threads help text for why this is needed at all despite
    # OMP_NUM_THREADS/MKL_NUM_THREADS/OPENBLAS_NUM_THREADS already being set
    # at launch.
    num_threads = args.num_threads
    if num_threads is None and os.environ.get("OMP_NUM_THREADS"):
        num_threads = int(os.environ["OMP_NUM_THREADS"])
    if num_threads is not None:
        torch.set_num_threads(num_threads)
        torch.set_num_interop_threads(num_threads)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seeds(args.seed)

    start = time.time()
    data_root = Path(args.data_root)
    data_path = data_root / args.dataset_name

    pert_data = PertData(str(data_root))
    pert_data.load(data_path=str(data_path))
    pert_data.prepare_split(
        split="simulation",
        seed=args.seed,
        train_gene_set_size=args.train_gene_set_size,
        combo_seen2_train_frac=args.combo_seen2_train_frac,
    )
    pert_data.get_dataloader(batch_size=args.batch_size, test_batch_size=args.batch_size)

    split_counts = []
    for split, conditions in pert_data.set2conditions.items():
        for condition in conditions:
            n_genes = len([gene for gene in str(condition).split("+") if gene != "ctrl"])
            split_counts.append({"split": split, "condition": str(condition), "n_perturbed_genes": n_genes})
    split_frame = pd.DataFrame(split_counts)
    split_frame.to_csv(output_dir / "gears_split_conditions.csv", index=False)
    with open(output_dir / "gears_split_subgroup.pkl", "wb") as handle:
        pickle.dump(pert_data.subgroup, handle)

    model = GEARS(pert_data, device=args.device, weight_bias_track=False)
    model.model_initialize(
        hidden_size=args.hidden_size,
        num_go_gnn_layers=args.num_go_gnn_layers,
        num_gene_gnn_layers=args.num_gene_gnn_layers,
        decoder_hidden_size=args.decoder_hidden_size,
        num_similar_genes_go_graph=args.num_similar_genes_go_graph,
        num_similar_genes_co_express_graph=args.num_similar_genes_co_express_graph,
        coexpress_threshold=args.coexpress_threshold,
    )
    model.train(epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay)
    model.save_model(str(output_dir / "model"))

    test_res = evaluate(pert_data.dataloader["test_loader"], model.best_model, model.config["uncertainty"], args.device)
    test_metrics, test_pert_metrics = compute_metrics(test_res)
    deeper = deeper_analysis(pert_data.adata, test_res)
    non_dropout = non_dropout_analysis(pert_data.adata, test_res)

    pd.DataFrame(test_pert_metrics).T.to_csv(output_dir / "gears_compute_metrics_by_condition.csv")
    pd.DataFrame(deeper).T.to_csv(output_dir / "gears_deeper_analysis_by_condition.csv")
    pd.DataFrame(non_dropout).T.to_csv(output_dir / "gears_non_dropout_analysis_by_condition.csv")
    subgroup_summary(test_pert_metrics, pert_data.subgroup["test_subgroup"]).to_csv(
        output_dir / "gears_compute_metrics_by_subgroup.csv",
        index=False,
    )
    subgroup_summary(deeper, pert_data.subgroup["test_subgroup"]).to_csv(
        output_dir / "gears_deeper_analysis_by_subgroup.csv",
        index=False,
    )
    subgroup_summary(non_dropout, pert_data.subgroup["test_subgroup"]).to_csv(
        output_dir / "gears_non_dropout_analysis_by_subgroup.csv",
        index=False,
    )
    save_condition_means(test_res, pert_data.adata.var["gene_name"].astype(str).tolist(), output_dir)

    summary = {
        "method": "GEARS local",
        "dataset": args.dataset_name,
        "data_root": str(data_root),
        "split": "simulation",
        "seed": args.seed,
        "train_gene_set_size": args.train_gene_set_size,
        "combo_seen2_train_frac": args.combo_seen2_train_frac,
        "device": args.device,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "elapsed_seconds": time.time() - start,
        "test_metrics": {key: float(value) for key, value in test_metrics.items()},
        "split_counts": split_frame.groupby(["split", "n_perturbed_genes"]).size().reset_index(name="n_conditions").to_dict(orient="records"),
    }
    with open(output_dir / "summary.json", "w") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
