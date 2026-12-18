#!/usr/bin/env python3
"""Score ARC/STATE predictions in the PING response benchmark format."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from run_cpa_pbmc_drug_panel import metrics_frame, top_residual_programs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "helpers"))
from scenario_summaries import role_groups, summary_rows as scenario_summary_rows  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, help="STATE run directory containing config.yaml and checkpoints.")
    parser.add_argument(
        "--inputs-dir",
        required=True,
        help="Directory created by prepare_arc_state_pbmc_new_drug.py.",
    )
    parser.add_argument("--checkpoint", default="final.ckpt")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--training-elapsed-seconds", type=float, default=0.0,
                        help="Wall-clock training time in seconds (passed in by the run script).")
    parser.add_argument("--top-n", type=int, default=10)
    return parser.parse_args()


def tensor_to_numpy(value) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def flatten_names(values) -> list[str]:
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy().tolist()
    if isinstance(values, np.ndarray):
        values = values.tolist()
    if isinstance(values, (list, tuple)):
        out = []
        for value in values:
            if isinstance(value, bytes):
                out.append(value.decode())
            else:
                out.append(str(value))
        return out
    return [str(values)]


def load_state_model(run_dir: Path, checkpoint: str):
    from cell_load.data_modules import PerturbationDataModule
    from state.tx.models.state_transition import StateTransitionPerturbationModel

    config_path = run_dir / "config.yaml"
    cfg = yaml.safe_load(config_path.read_text())
    data_module = PerturbationDataModule.load_state(run_dir / "data_module.torch")
    data_module.batch_size = 1
    data_module.setup(stage="test")

    var_dims = data_module.get_var_dims()
    model_kwargs = cfg["model"]["kwargs"]
    model_init_kwargs = {
        "input_dim": var_dims["input_dim"],
        "hidden_dim": model_kwargs["hidden_dim"],
        "gene_dim": var_dims["gene_dim"],
        "hvg_dim": var_dims["hvg_dim"],
        "output_dim": var_dims["output_dim"],
        "pert_dim": var_dims["pert_dim"],
        **model_kwargs,
    }
    checkpoint_path = run_dir / "checkpoints" / checkpoint
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")
    model = StateTransitionPerturbationModel.load_from_checkpoint(
        checkpoint_path,
        weights_only=False,
        **model_init_kwargs,
    )
    model.eval()
    return cfg, data_module, model


def collect_state_responses(data_module, model) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    loader = data_module.test_dataloader()
    if loader is None:
        raise ValueError("STATE data module has no test dataloader")

    sums: dict[str, dict[str, np.ndarray | int]] = {}
    device = next(model.parameters()).device
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            batch = {key: (value.to(device) if isinstance(value, torch.Tensor) else value) for key, value in batch.items()}
            pred = model.predict_step(batch, batch_idx, padded=False)
            pred_x = tensor_to_numpy(pred["preds"]).astype(np.float64)
            obs_x = tensor_to_numpy(pred["pert_cell_emb"]).astype(np.float64)
            ctrl_x = tensor_to_numpy(pred["ctrl_cell_emb"]).astype(np.float64)
            if pred_x.ndim == 3:
                pred_x = pred_x.reshape(-1, pred_x.shape[-1])
            if obs_x.ndim == 3:
                obs_x = obs_x.reshape(-1, obs_x.shape[-1])
            if ctrl_x.ndim == 3:
                ctrl_x = ctrl_x.reshape(-1, ctrl_x.shape[-1])
            names = flatten_names(pred["pert_name"])
            if len(names) != pred_x.shape[0]:
                if len(names) == 1:
                    names = names * pred_x.shape[0]
                else:
                    raise ValueError(f"Batch name count {len(names)} does not match predictions {pred_x.shape[0]}")
            pred_delta = pred_x - ctrl_x
            obs_delta = obs_x - ctrl_x
            for i, pert in enumerate(names):
                bucket = sums.setdefault(
                    pert,
                    {
                        "predicted": np.zeros(pred_delta.shape[1], dtype=np.float64),
                        "observed": np.zeros(obs_delta.shape[1], dtype=np.float64),
                        "n_cells": 0,
                    },
                )
                bucket["predicted"] += pred_delta[i]
                bucket["observed"] += obs_delta[i]
                bucket["n_cells"] += 1

    rows = []
    observed = {}
    predicted = {}
    for pert, bucket in sums.items():
        n = int(bucket["n_cells"])
        rows.append({"state_pert": pert, "n_cells": n})
        observed[pert] = bucket["observed"] / n
        predicted[pert] = bucket["predicted"] / n

    obs_frame = pd.DataFrame.from_dict(observed, orient="index")
    pred_frame = pd.DataFrame.from_dict(predicted, orient="index")
    counts = pd.DataFrame(rows)
    return obs_frame, pred_frame, counts


def make_summaries(
    method: str,
    condition_ids: list[str],
    observed: np.ndarray,
    predicted: np.ndarray,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    metrics = metrics_frame(condition_ids, observed, predicted, metadata)
    return metrics, pd.DataFrame(scenario_summary_rows(method, metrics, observed, predicted, role_groups(metrics)))


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    inputs_dir = Path(args.inputs_dir)
    out = Path(args.output_dir) if args.output_dir else run_dir / "ping_response_score"
    out.mkdir(parents=True, exist_ok=True)
    inference_started = time.time()

    cfg, data_module, model = load_state_model(run_dir, args.checkpoint)
    state_observed_by_pert, state_pred_by_pert, counts = collect_state_responses(data_module, model)
    counts.to_csv(out / "state_test_cells_by_perturbation.csv", index=False)
    standardization_path = inputs_dir / "feature_standardization.csv"
    if standardization_path.exists():
        standardization = pd.read_csv(standardization_path)
        response_scale = standardization["scale"].to_numpy(dtype=float)
    else:
        response_scale = np.ones(state_pred_by_pert.shape[1], dtype=float)

    prediction_conditions = pd.read_csv(inputs_dir / "prediction_conditions.csv")
    available = set(state_pred_by_pert.index.astype(str))
    prediction_conditions = prediction_conditions[prediction_conditions["state_pert"].astype(str).isin(available)].copy()
    if prediction_conditions.empty:
        raise ValueError("No prediction conditions have STATE predictions")

    condition_ids = prediction_conditions["condition_id"].astype(str).tolist()
    # Columns are the prepared input's genes, in its var order (prepare_arc_state_pbmc_new_drug.py).
    import anndata as ad

    genes = ad.read_h5ad(inputs_dir / "state_pbmc_holdout50_program_scores.h5ad", backed="r").var_names.astype(str)
    if len(genes) != state_pred_by_pert.shape[1]:
        raise ValueError(f"{len(genes)} input genes vs {state_pred_by_pert.shape[1]} STATE output columns")
    program_names = list(genes)
    predicted = np.vstack([state_pred_by_pert.loc[str(pert)].to_numpy(dtype=float) for pert in prediction_conditions["state_pert"]])
    observed_cell = np.vstack(
        [state_observed_by_pert.loc[str(pert)].to_numpy(dtype=float) for pert in prediction_conditions["state_pert"]]
    )
    predicted = predicted * response_scale
    observed_cell = observed_cell * response_scale

    pd.DataFrame(predicted, index=condition_ids, columns=program_names).to_csv(out / "predicted_response.csv")
    pd.DataFrame(observed_cell, index=condition_ids, columns=program_names).to_csv(out / "observed_response.csv")
    pd.DataFrame(observed_cell, index=condition_ids, columns=program_names).to_csv(out / "observed_cell_matched_response.csv")
    prediction_conditions.to_csv(out / "prediction_conditions.csv", index=False)

    cell_metrics, cell_summary = make_summaries(
        "ARC/STATE small Morgan",
        condition_ids,
        observed_cell,
        predicted,
        prediction_conditions,
    )
    cell_metrics.to_csv(out / "prediction_metrics_by_condition.csv", index=False)
    cell_metrics.to_csv(out / "prediction_metrics_by_condition_cell_matched.csv", index=False)
    # Write canonical summary CSV for paper_figures.py
    canonical_summary = cell_summary[cell_summary["group"] == "overall"].drop(columns=["group"], errors="ignore")
    canonical_summary.to_csv(out / "prediction_metrics_summary.csv", index=False)
    cell_summary.insert(1, "target", "state_cell_matched")
    cell_summary.to_csv(out / "prediction_metrics_summary_cell_matched.csv", index=False)

    top_residual_programs(condition_ids, program_names, observed_cell, predicted, args.top_n).to_csv(
        out / "top_prediction_residual_programs.csv", index=False
    )

    inference_seconds = round(time.time() - inference_started, 1)
    run_summary = {
        "method": "ARC/STATE small Morgan",
        "run_dir": str(run_dir),
        "checkpoint": args.checkpoint,
        "inputs_dir": str(inputs_dir),
        "output_dir": str(out),
        "n_prediction_conditions": int(len(condition_ids)),
        "elapsed_seconds": inference_seconds + float(args.training_elapsed_seconds),
        "inference_elapsed_seconds": inference_seconds,
        "training_elapsed_seconds": float(args.training_elapsed_seconds),
        "state_cell_matched_summary": cell_summary.to_dict(orient="records"),
    }
    (out / "summary.json").write_text(json.dumps(run_summary, indent=2) + "\n")
    print(json.dumps(run_summary, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("WANDB_MODE", "disabled")
    main()
