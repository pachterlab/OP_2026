#!/usr/bin/env python3
"""Retrain GEARS itself under the all-singles regime, as a same-information
check against the PING (all-singles) / additive-baseline (all-singles) rows
of Supplemental Table S8.

Unlike CIPHER and scGen, GEARS has no structural barrier to an all-singles
training set -- it is trained end-to-end on whatever conditions it is given
-- so there is no reason its row in Table S8 has to reflect only its
ordinary strict-split training. This script retrains GEARS with a custom
GEARS ``PertData`` split (``prepare_split(split="custom", ...)``) built from
an existing ``run_gears_norman_local.py`` output directory for the same
seed:

  * ``train``: every single-gene condition in the dataset (both the ones
    GEARS's own simulation split assigned to train and the ones it held out
    as test/val singles), plus ``ctrl``; no double-gene conditions at all.
  * ``val``: reused as-is from the standard split (some of its single-gene
    conditions therefore also appear in ``train`` here -- val is only used
    by GEARS internally for epoch-level monitoring/checkpoint selection, not
    for anything reported, so this leakage does not affect the reported
    test-double metrics).
  * ``test``: fixed at the standard split's held-out double-gene test
    conditions, identical to the
    evaluation set used by ``run_norman_ping_all_singles.py`` and
    ``run_norman_additive_baseline.py``, so all rows in Table S8 are scored
    on the same held-out doubles.

Predicted/observed condition means for the test doubles are scored with the
same ``gears_condition_metrics``/``summarize_gears_metrics`` machinery used
for every other Table S8 row, so the Top-20 DE MSE/Pearson numbers are
directly comparable.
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
import scipy.sparse as sp
import torch

from gears import GEARS, PertData
from gears.inference import compute_metrics, deeper_analysis, evaluate, non_dropout_analysis

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "helpers"))
from gears_style_metrics import de_indices_by_condition, gears_condition_metrics, summarize_gears_metrics  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gears-dir",
        required=True,
        help=(
            "Existing run_gears_norman_local.py output directory for this seed "
            "(reads gears_split_conditions.csv to fix the held-out test doubles "
            "and reuse the original val split)."
        ),
    )
    parser.add_argument("--data-root", default="data/geo_norman_gears")
    parser.add_argument("--dataset-name", default="norman")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--variant", choices=("all_singles",), required=True)
    parser.add_argument("--seed", type=int, required=True)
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
    return parser.parse_args()


def set_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_custom_split(gears_dir: Path, variant: str) -> dict[str, list[str]]:
    split_frame = pd.read_csv(gears_dir / "gears_split_conditions.csv")
    split_frame["condition"] = split_frame["condition"].astype(str)

    test_doubles = split_frame.loc[
        (split_frame["split"] == "test") & (split_frame["n_perturbed_genes"] == 2), "condition"
    ].tolist()
    val_conditions = split_frame.loc[split_frame["split"] == "val", "condition"].tolist()
    single_conditions = split_frame.loc[split_frame["n_perturbed_genes"] == 1, "condition"].tolist()

    train_conditions = ["ctrl"] + sorted(set(single_conditions))

    overlap = set(train_conditions) & set(test_doubles)
    if overlap:
        raise ValueError(f"Train/test overlap in custom split: {sorted(overlap)[:5]}")
    if not test_doubles:
        raise ValueError(f"No held-out test doubles found in {gears_dir / 'gears_split_conditions.csv'}")

    return {"train": train_conditions, "val": val_conditions, "test": test_doubles}


def save_condition_means(
    test_res: dict, gene_names: list[str], out_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows_pred, rows_truth, condition_order = [], [], []
    for condition in sorted(np.unique(test_res["pert_cat"]).astype(str)):
        idx = np.flatnonzero(test_res["pert_cat"].astype(str) == condition)
        condition_order.append(condition)
        rows_pred.append(np.asarray(test_res["pred"][idx]).mean(axis=0))
        rows_truth.append(np.asarray(test_res["truth"][idx]).mean(axis=0))
    pred_df = pd.DataFrame(rows_pred, index=condition_order, columns=gene_names)
    truth_df = pd.DataFrame(rows_truth, index=condition_order, columns=gene_names)
    pred_df.to_csv(out_dir / "predicted_mean_expression.csv")
    truth_df.to_csv(out_dir / "observed_mean_expression.csv")
    return pred_df, truth_df


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seeds(args.seed)
    started = time.time()

    gears_dir = Path(args.gears_dir)
    data_root = Path(args.data_root)
    data_path = data_root / args.dataset_name

    split_dict = build_custom_split(gears_dir, args.variant)
    split_pickle = out_dir / "custom_split.pkl"
    with open(split_pickle, "wb") as handle:
        pickle.dump(split_dict, handle)

    pert_data = PertData(str(data_root))
    pert_data.load(data_path=str(data_path))
    pert_data.prepare_split(split="custom", split_dict_path=str(split_pickle))
    pert_data.get_dataloader(batch_size=args.batch_size, test_batch_size=args.batch_size)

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
    model.save_model(str(out_dir / "model"))

    test_res = evaluate(
        pert_data.dataloader["test_loader"], model.best_model, model.config["uncertainty"], args.device
    )
    test_metrics, test_pert_metrics = compute_metrics(test_res)
    deeper = deeper_analysis(pert_data.adata, test_res)
    non_dropout = non_dropout_analysis(pert_data.adata, test_res)

    pd.DataFrame(test_pert_metrics).T.to_csv(out_dir / "gears_compute_metrics_by_condition.csv")
    pd.DataFrame(deeper).T.to_csv(out_dir / "gears_deeper_analysis_by_condition.csv")
    pd.DataFrame(non_dropout).T.to_csv(out_dir / "gears_non_dropout_analysis_by_condition.csv")

    gene_names = pert_data.adata.var["gene_name"].astype(str).tolist()
    pred_df, obs_df = save_condition_means(test_res, gene_names, out_dir)

    ctrl_mask = (pert_data.adata.obs["condition"].astype(str) == "ctrl").to_numpy()
    x_ctrl = pert_data.adata.X[ctrl_mask]
    control_mean = (
        np.asarray(x_ctrl.mean(axis=0)).ravel() if sp.issparse(x_ctrl) else np.asarray(x_ctrl, dtype=float).mean(axis=0)
    )

    de_index_by_condition = de_indices_by_condition(pert_data.adata, list(pred_df.index))

    rows = []
    for condition in pred_df.index:
        rows.append(
            gears_condition_metrics(
                model=f"gears_{args.variant}",
                target=args.variant,
                condition=condition,
                split="test",
                subgroup="",
                n_perturbed_genes=2,
                predicted_mean=pred_df.loc[condition].to_numpy(dtype=float),
                observed_mean=obs_df.loc[condition].to_numpy(dtype=float),
                control_mean=control_mean,
                de_indices=de_index_by_condition.get(condition, {}),
            )
        )
    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(out_dir / "prediction_metrics_by_condition.csv", index=False)
    summary_df = summarize_gears_metrics(metrics_df)
    summary_df.to_csv(out_dir / "prediction_metrics_summary.csv", index=False)

    all_singles_summary = {
        "variant": args.variant,
        "n_conditions": int(len(metrics_df)),
        "mse_top20_de": float(metrics_df["mse_top20_de"].mean()),
        "pearson_top20_de": float(metrics_df["pearson_top20_de"].mean()),
    }
    pd.DataFrame([all_singles_summary]).to_csv(out_dir / "all_singles_top20_de_summary.csv", index=False)

    details = {
        "method": f"GEARS ({args.variant.replace('_', '-')}), retrained under the all-singles "
        "regime (Supplemental Table S8)",
        "gears_dir": str(gears_dir),
        "variant": args.variant,
        "seed": args.seed,
        "n_train_conditions": len(split_dict["train"]),
        "n_val_conditions": len(split_dict["val"]),
        "n_test_conditions": len(split_dict["test"]),
        "epochs": args.epochs,
        "device": args.device,
        "elapsed_seconds": round(time.time() - started, 1),
        **all_singles_summary,
    }
    with open(out_dir / "summary.json", "w") as handle:
        json.dump(details, handle, indent=2)
    print(json.dumps(details, indent=2))


if __name__ == "__main__":
    main()
