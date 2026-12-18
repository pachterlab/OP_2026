#!/usr/bin/env python3
"""Train and score scFoundation-GEARS locally on the Norman simulation split.

Same standard-split comparison as `run_gears_norman_local.py` (vanilla
GEARS), but with scFoundation's pretrained 100M-parameter encoder frozen in
as GEARS's per-cell gene embedding source (`model_type=maeautobin`,
`finetune_method=frozen`), matching the paper's own GEARS integration
(Hao et al. 2024, Nature Methods, doi:10.1038/s41592-024-02305-7).

Requires GPU: scFoundation's encoder runs live inside every forward pass
(frozen weights, no backprop, but still a full transformer forward pass per
cell per step) -- CPU measured ~7s/cell, GPU ~0.3s/cell. Run this on a GPU
machine.

Data: `data/geo_norman_gears_scfoundation/norman/perturb_processed.h5ad`,
built by `prepare_scfoundation_norman_data.py` (the GEO-derived panel mapped
onto scFoundation's 19,264-gene vocabulary). The model runs on its own
GEARS `DataSplitter` split.

Usage:
  conda activate ping
  python benchmarks/norman/run_scfoundation_gears_norman_local.py \\
      --output-dir results/norman_scfoundation_gears_geo/seed1 --seed 1 --device cuda
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

SCFOUNDATION_DIR = Path(__file__).resolve().parent.parent.parent / "external" / "scFoundation"
SCFOUNDATION_GEARS_DIR = SCFOUNDATION_DIR / "GEARS"
if not SCFOUNDATION_GEARS_DIR.exists():
    raise SystemExit(f"{SCFOUNDATION_GEARS_DIR} not found -- vendor scFoundation first (see setup_server.sh)")
# GEARS/modules/encoders.py does `sys.path.append("../model/")`, a
# cwd-relative path that only resolves correctly if run with cwd=GEARS/.
# Put the real absolute path on sys.path ourselves so `from load import *`
# works regardless of the caller's cwd.
sys.path.insert(0, str(SCFOUNDATION_DIR / "model"))
sys.path.insert(0, str(SCFOUNDATION_GEARS_DIR))

from gears import GEARS, PertData  # noqa: E402
from gears.inference import compute_metrics, deeper_analysis, evaluate, non_dropout_analysis  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run scFoundation-GEARS locally on the Norman benchmark.")
    parser.add_argument("--data-root", default="data/geo_norman_gears_scfoundation")
    parser.add_argument("--dataset-name", default="norman")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--train-gene-set-size", type=float, default=0.75)
    parser.add_argument("--combo-seen2-train-frac", type=float, default=0.75)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--test-batch-size", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--hidden-size", type=int, default=512, help="Must equal scFoundation decoder hidden_dim (512).")
    parser.add_argument("--num-go-gnn-layers", type=int, default=1)
    parser.add_argument("--num-gene-gnn-layers", type=int, default=1)
    parser.add_argument("--decoder-hidden-size", type=int, default=16)
    parser.add_argument("--num-similar-genes-go-graph", type=int, default=20)
    parser.add_argument("--num-similar-genes-co-express-graph", type=int, default=20)
    parser.add_argument("--coexpress-threshold", type=float, default=0.4)
    parser.add_argument(
        "--singlecell-model-path",
        default="external/scFoundation/model/models/models.ckpt",
    )
    parser.add_argument("--bin-set", default="autobin_resolution_append")
    parser.add_argument("--finetune-method", default="frozen", choices=("frozen", "finetune", "finetune_lr_1"))
    parser.add_argument("--accumulation-steps", type=int, default=5)
    parser.add_argument("--mode", default="v1")
    parser.add_argument("--highres", type=int, default=0)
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
    if not torch.cuda.is_available() and args.device == "cuda":
        raise SystemExit("--device cuda requested but CUDA is not available on this machine.")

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
    split_source = "DataSplitter"
    pert_data.get_dataloader(batch_size=args.batch_size, test_batch_size=args.test_batch_size)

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
        model_type="maeautobin",
        bin_set=args.bin_set,
        load_path=args.singlecell_model_path,
        finetune_method=args.finetune_method,
        accumulation_steps=args.accumulation_steps,
        mode=args.mode,
        highres=args.highres,
    )
    model.train(epochs=args.epochs, result_dir=str(output_dir), lr=args.lr, weight_decay=args.weight_decay)
    model.save_model(str(output_dir / "model"))

    eval_skips_before = getattr(evaluate, "oom_skipped_batches", 0)
    test_res = evaluate(pert_data.dataloader["test_loader"], model.best_model, model.config["uncertainty"], args.device)
    test_oom_skipped_batches = getattr(evaluate, "oom_skipped_batches", 0) - eval_skips_before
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
        "method": "scFoundation-GEARS local",
        "dataset": args.dataset_name,
        "data_root": str(data_root),
        "split": "simulation",
        "split_source": split_source,
        "seed": args.seed,
        "train_gene_set_size": args.train_gene_set_size,
        "combo_seen2_train_frac": args.combo_seen2_train_frac,
        "device": args.device,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "singlecell_model_path": args.singlecell_model_path,
        "finetune_method": args.finetune_method,
        "elapsed_seconds": time.time() - start,
        # Training steps / test-eval batches skipped on GPU out-of-memory (patch_scfoundation_compat.py).
        "oom_skipped_train_steps": int(getattr(model, "oom_skipped_steps", 0)),
        "oom_skipped_test_batches": int(test_oom_skipped_batches),
        "test_metrics": {key: float(value) for key, value in test_metrics.items()},
        "split_counts": split_frame.groupby(["split", "n_perturbed_genes"]).size().reset_index(name="n_conditions").to_dict(orient="records"),
    }
    with open(output_dir / "summary.json", "w") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
