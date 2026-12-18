#!/usr/bin/env python3
"""Run a CellOT benchmark on the focused PBMC CD3 drug panel, with CellOT's own single-cell RNA-seq pipeline.

CellOT (Bunne et al. 2023) learns an unpaired optimal-transport map from control cells to one perturbation's cells.
For scRNA-seq its package (``cellot.data.cell``'s ``ae_emb`` path, the sci-Plex/Kang tasks) does not transport
genes directly: it first trains an autoencoder (``cellot.models.ae.AutoEncoder``; configs/models/scgen.yaml: hidden
[512, 512], latent 50, Adam lr 1e-3, weight decay 1e-5, step-LR x0.5 every 100k, 250k iterations, best by
validation loss) on log-normalized expression, learns the ICNN transport maps in that latent space
(configs/models/cellot.yaml: hidden [64]*4, Adam lr 1e-4, betas (0.5, 0.9), 100k iterations, 10 inner g-steps,
fnorm penalty 1, best by validation MMD every 250 steps), and decodes back to genes. This script does the same, on
every gene of the input (logcp10k, all genes expressed in >= 10 cells).

CellOT is not chemically conditional, so the held-out-pair benchmark trains one map per observed single drug and
predicts a pair by adding the two maps' gene-space displacements on matched control cells,
decode(T_d(z)) - decode(z) for z the controls' codes (the decoder's reconstruction bias cancels). Pair cells are
never used for training, by the autoencoder or by any map.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch

from pbmc_utils import clean_json
from run_cpa_pbmc_drug_panel import (
    choose_condition_cells,
    cell_matched_response,
    dense,
    matched_control_indices,
    metrics_frame,
    summarize_metrics,
    top_residual_programs,
)
from run_chemcpa_pbmc_drug_panel import assign_splits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/pbmc_drug_panel_cd3.h5ad")
    parser.add_argument("--output-dir", default="pbmc_drug_panel_cellot_gene_space_all_pairs")
    parser.add_argument("--condition-col", default="sample_id")
    parser.add_argument("--batch-col", default="batch")
    parser.add_argument("--cell-type-col", default="cell_type_coarse")
    parser.add_argument("--panel-role-col", default="panel_role")
    parser.add_argument("--drug-a-col", default="drug_a")
    parser.add_argument("--drug-b-col", default="drug_b")
    parser.add_argument("--category-a-col", default="drug_category_a")
    parser.add_argument("--category-b-col", default="drug_category_b")
    parser.add_argument("--max-pairs", type=int, default=0)
    parser.add_argument("--cells-per-condition", type=int, default=0)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=256, help="CellOT's dataloader batch size (tasks configs)")
    # autoencoder (CellOT configs/models/scgen.yaml)
    parser.add_argument("--ae-latent-dim", type=int, default=50)
    parser.add_argument("--ae-hidden-units", type=int, nargs="+", default=[512, 512])
    parser.add_argument("--ae-n-iters", type=int, default=250000)
    parser.add_argument("--ae-learning-rate", type=float, default=1e-3)
    parser.add_argument("--ae-weight-decay", type=float, default=1e-5)
    parser.add_argument("--ae-lr-step", type=int, default=100000)
    parser.add_argument("--ae-lr-gamma", type=float, default=0.5)
    parser.add_argument("--ae-eval-freq", type=int, default=2500)
    # transport maps (CellOT configs/models/cellot.yaml)
    parser.add_argument("--n-iters", type=int, default=100000)
    parser.add_argument("--n-inner-iters", type=int, default=10)
    parser.add_argument("--eval-freq", type=int, default=250)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--beta1", type=float, default=0.5)
    parser.add_argument("--beta2", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--hidden-width", type=int, default=64)
    parser.add_argument("--hidden-layers", type=int, default=4)
    parser.add_argument("--fnorm-penalty", type=float, default=1.0)
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                        help="device for the autoencoder and prediction; the maps always train on CPU workers")
    parser.add_argument("--map-workers", type=int, default=6, help="parallel single-thread CPU processes for the maps")
    return parser.parse_args()


def sample_batch(x: torch.Tensor, batch_size: int) -> torch.Tensor:
    idx = torch.randint(x.shape[0], (batch_size,), device=x.device)
    return x[idx]


def train_autoencoder(x_train: np.ndarray, x_valid: np.ndarray, args: argparse.Namespace, device: torch.device):
    """CellOT's train_auto_encoder loop: Adam + step LR, best model by validation reconstruction loss."""
    from cellot.models.ae import AutoEncoder

    model = AutoEncoder(input_dim=x_train.shape[1], latent_dim=args.ae_latent_dim,
                        hidden_units=list(args.ae_hidden_units), beta=0.0, dropout=0.0).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.ae_learning_rate, weight_decay=args.ae_weight_decay)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=args.ae_lr_step, gamma=args.ae_lr_gamma)
    xt = torch.as_tensor(x_train, device=device)
    xv = torch.as_tensor(x_valid, device=device)
    best, best_state, history = np.inf, None, []
    for step in range(args.ae_n_iters):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss, _, _ = model(sample_batch(xt, args.batch_size))
        loss = loss.mean()
        loss.backward()
        opt.step()
        sched.step()
        if step % args.ae_eval_freq == 0 or step == args.ae_n_iters - 1:
            model.eval()
            with torch.no_grad():
                vloss = sum(model(xv[i:i + 4096])[0].sum().item() for i in range(0, len(xv), 4096)) / len(xv)
            history.append({"step": step, "train_loss": float(loss.item()), "valid_loss": vloss})
            if vloss < best:
                best = vloss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"autoencoder step {step}: train {loss.item():.5f} valid {vloss:.5f}", flush=True)
    model.load_state_dict(best_state)
    model.eval()
    return model, pd.DataFrame(history), best


def encode(model, x: np.ndarray, device: torch.device) -> np.ndarray:
    with torch.no_grad():
        return np.vstack([model.encode(torch.as_tensor(x[i:i + 4096], device=device)).cpu().numpy()
                          for i in range(0, len(x), 4096)])


def decode(model, z: np.ndarray, device: torch.device) -> np.ndarray:
    with torch.no_grad():
        return np.vstack([model.decode(torch.as_tensor(z[i:i + 4096], device=device)).cpu().numpy()
                          for i in range(0, len(z), 4096)])


def init_icnn(input_dim: int, args: argparse.Namespace, fnorm_penalty: float = 0.0):
    from cellot.networks.icnns import ICNN

    def uniform_init(weight):
        return torch.nn.init.uniform_(weight, b=0.1)

    return ICNN(
        input_dim=input_dim,
        hidden_units=[args.hidden_width] * args.hidden_layers,
        softplus_W_kernels=False,
        fnorm_penalty=fnorm_penalty,
        kernel_init_fxn=uniform_init,
    )


def train_single_drug_map(
    source_train: np.ndarray,
    target_train: np.ndarray,
    source_valid: np.ndarray,
    target_valid: np.ndarray,
    drug: str,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[torch.nn.Module, pd.DataFrame, dict[str, float]]:
    """CellOT's train_cellot loop in the latent space; keeps the g with the lowest validation MMD."""
    from cellot.models.cellot import compute_loss_f, compute_loss_g, compute_w2_distance
    from cellot.losses.mmd import compute_scalar_mmd

    dim = source_train.shape[1]
    f = init_icnn(dim, args, fnorm_penalty=0.0).to(device)
    g = init_icnn(dim, args, fnorm_penalty=args.fnorm_penalty).to(device)
    opt_f = torch.optim.Adam(f.parameters(), lr=args.learning_rate, betas=(args.beta1, args.beta2),
                             weight_decay=args.weight_decay)
    opt_g = torch.optim.Adam(g.parameters(), lr=args.learning_rate, betas=(args.beta1, args.beta2),
                             weight_decay=args.weight_decay)
    source_train_t = torch.as_tensor(source_train.astype(np.float32), device=device)
    target_train_t = torch.as_tensor(target_train.astype(np.float32), device=device)
    valid_source = torch.as_tensor(source_valid.astype(np.float32), device=device)
    valid_target = torch.as_tensor(target_valid.astype(np.float32), device=device)
    history = []
    best_state = None
    best_mmd = np.inf

    for step in range(1, args.n_iters + 1):
        target = sample_batch(target_train_t, args.batch_size)
        for _ in range(args.n_inner_iters):
            source = sample_batch(source_train_t, args.batch_size).requires_grad_(True)
            opt_g.zero_grad(set_to_none=True)
            gl = compute_loss_g(f, g, source).mean()
            if g.fnorm_penalty > 0:
                gl = gl + g.penalize_w()
            gl.backward()
            opt_g.step()

        source = sample_batch(source_train_t, args.batch_size).requires_grad_(True)
        opt_f.zero_grad(set_to_none=True)
        fl = compute_loss_f(f, g, source, target).mean()
        fl.backward()
        opt_f.step()
        f.clamp_w()

        if step % args.eval_freq == 0 or step == 1:
            sample_n = min(len(valid_source), len(valid_target), 1024)
            s_idx = torch.randperm(len(valid_source), device=device)[:sample_n]
            t_idx = torch.randperm(len(valid_target), device=device)[:sample_n]
            source_eval = valid_source[s_idx].clone().detach().requires_grad_(True)
            target_eval = valid_target[t_idx]
            pred_eval = g.transport(source_eval).detach()
            w2 = float(compute_w2_distance(f, g, source_eval, target_eval, pred_eval).item())
            mmd = float(compute_scalar_mmd(target_eval.cpu().numpy(), pred_eval.cpu().numpy()))
            history.append({"drug": drug, "step": step, "g_loss": float(gl.item()), "f_loss": float(fl.item()),
                            "valid_mmd": mmd, "valid_w2": w2})
            if np.isfinite(mmd) and mmd < best_mmd:
                best_mmd = mmd
                best_state = {k: v.detach().cpu().clone() for k, v in g.state_dict().items()}

    if best_state is not None:
        g.load_state_dict(best_state)
    hist = pd.DataFrame(history)
    summary = {
        "drug": drug,
        "n_source_train": int(len(source_train)),
        "n_target_train": int(len(target_train)),
        "n_source_valid": int(len(source_valid)),
        "n_target_valid": int(len(target_valid)),
        "steps_run": int(args.n_iters),
        "initial_valid_mmd": float(hist["valid_mmd"].iloc[0]),
        "best_valid_mmd": float(best_mmd),
        "best_step": int(hist.loc[hist["valid_mmd"].idxmin(), "step"]),
    }
    return g, hist, summary


def _train_map_worker(task: tuple) -> tuple:
    """One drug's map in a CPU worker process (1 thread), seeded per drug so results do not depend on the number of
    workers or their order. Returns the state dict (CPU tensors), history and summary."""
    i, drug, src_tr, tgt_tr, src_va, tgt_va, args = task
    torch.set_num_threads(1)
    torch.manual_seed(args.seed * 1000 + i)
    g, hist, summary = train_single_drug_map(src_tr, tgt_tr, src_va, tgt_va, drug, args, torch.device("cpu"))
    print(f"finished CellOT map {i} drug={drug} best_valid_mmd={summary['best_valid_mmd']:.4f} "
          f"(initial {summary['initial_valid_mmd']:.4f}, best step {summary['best_step']})", flush=True)
    return drug, {k: v.cpu() for k, v in g.state_dict().items()}, hist, summary


def transport_latent(g: torch.nn.Module, z: np.ndarray, device: torch.device, batch_size: int) -> np.ndarray:
    g.eval()
    rows = []
    for start in range(0, len(z), batch_size):
        batch = torch.as_tensor(z[start:start + batch_size].astype(np.float32), device=device).requires_grad_(True)
        rows.append(g.transport(batch).detach().cpu().numpy())
    return np.vstack(rows)


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    rng = np.random.default_rng(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
                          else "cpu")

    adata = ad.read_h5ad(args.input)
    adata.obs_names_make_unique()
    if args.cells_per_condition > 0:
        keep = choose_condition_cells(adata.obs, args.condition_col, args.cells_per_condition, args.seed)
        adata = adata[keep].copy()

    for col in [args.condition_col, args.batch_col, args.cell_type_col, args.panel_role_col, args.drug_a_col,
                args.drug_b_col, args.category_a_col, args.category_b_col]:
        if col not in adata.obs:
            raise ValueError(f"Missing required obs column {col!r}")
        adata.obs[col] = adata.obs[col].astype(str)

    pair_meta = (
        adata.obs.loc[
            adata.obs[args.panel_role_col] == "pair",
            [args.condition_col, args.drug_a_col, args.drug_b_col, args.category_a_col, args.category_b_col],
        ]
        .drop_duplicates(args.condition_col)
        .sort_values(args.condition_col)
    )
    if args.max_pairs > 0:
        pair_meta = pair_meta.head(args.max_pairs)
        keep_conditions = set(pair_meta[args.condition_col]) | set(
            adata.obs.loc[adata.obs[args.panel_role_col] != "pair", args.condition_col]
        )
        adata = adata[adata.obs[args.condition_col].isin(keep_conditions)].copy()

    heldout_pairs = set(pair_meta[args.condition_col].astype(str))
    assign_splits(adata, args, heldout_pairs)
    adata.obs["cellot_split"] = adata.obs["chemcpa_split"].astype(str)

    obs = adata.obs
    split = obs["cellot_split"].astype(str).to_numpy()
    role = obs[args.panel_role_col].astype(str).to_numpy()
    x_all = dense(adata.X).astype(np.float32)  # logcp10k, CellOT's log-normalized input

    # Autoencoder on the training split's controls and singles (pairs are "ood" and never seen).
    ae_started = time.time()
    ae, ae_hist, ae_best = train_autoencoder(x_all[split == "train"], x_all[split == "valid"], args, device)
    ae_hist.to_csv(out / "cellot_autoencoder_history.csv", index=False)
    ae_seconds = time.time() - ae_started
    z_all = encode(ae, x_all, device)

    control_train_idx = np.where((role == "control") & (split == "train"))[0]
    control_valid_idx = np.where((role == "control") & (split == "valid"))[0]
    if len(control_valid_idx) < 4:
        control_valid_idx = control_train_idx

    single_obs = obs.loc[obs[args.panel_role_col] == "single"].copy()
    drugs = sorted(single_obs[args.drug_a_col].astype(str).unique())
    drug_col = obs[args.drug_a_col].astype(str).to_numpy()
    tasks = []
    for i, drug in enumerate(drugs, start=1):
        target_train_idx = np.where((role == "single") & (split == "train") & (drug_col == drug))[0]
        target_valid_idx = np.where((role == "single") & (split == "valid") & (drug_col == drug))[0]
        if len(target_valid_idx) < 4:
            target_valid_idx = target_train_idx
        if len(target_train_idx) == 0:
            raise ValueError(f"No training cells for single drug {drug!r}")
        print(f"queued CellOT map {i}/{len(drugs)} drug={drug} target_train={len(target_train_idx)} "
              f"target_valid={len(target_valid_idx)}", flush=True)
        tasks.append((i, drug, z_all[control_train_idx], z_all[target_train_idx], z_all[control_valid_idx],
                      z_all[target_valid_idx], args))
    # The maps (latent 50, ICNN [64]*4) are launch-overhead bound on a GPU and independent of each other, so they
    # train in parallel single-thread CPU processes.
    maps_started = time.time()
    with ProcessPoolExecutor(max_workers=args.map_workers, mp_context=mp.get_context("spawn")) as pool:
        results = list(pool.map(_train_map_worker, tasks))
    maps_seconds = time.time() - maps_started
    maps: dict[str, torch.nn.Module] = {}
    history_rows = []
    map_summaries = []
    for drug, state, hist, summary in results:
        g = init_icnn(args.ae_latent_dim, args, fnorm_penalty=args.fnorm_penalty).to(device)
        g.load_state_dict(state)
        maps[drug] = g
        history_rows.append(hist)
        map_summaries.append(summary)
    pd.concat(history_rows, ignore_index=True).to_csv(out / "cellot_training_history.csv", index=False)
    pd.DataFrame(map_summaries).to_csv(out / "cellot_single_drug_map_summary.csv", index=False)

    control_indices = np.where(role == "control")[0]
    singles = (
        obs.loc[obs[args.panel_role_col] == "single", [args.condition_col, args.drug_a_col, args.category_a_col]]
        .drop_duplicates(args.condition_col)
        .copy()
    )
    single_rows = []
    for condition_id in singles[args.condition_col].astype(str):
        response, _, _ = cell_matched_response(adata, condition_id, control_indices, args.condition_col,
                                               args.batch_col, args.cell_type_col, rng)
        drug = str(singles.loc[singles[args.condition_col].astype(str) == condition_id, args.drug_a_col].iloc[0])
        category = str(singles.loc[singles[args.condition_col].astype(str) == condition_id, args.category_a_col].iloc[0])
        single_rows.append({"condition_id": condition_id, "drug": drug, "category": category, "response": response})
    single_df = pd.DataFrame(single_rows)
    single_mean = {}
    single_meta_rows = []
    for drug, group in single_df.groupby("drug", observed=False):
        mat = np.vstack(group["response"].to_numpy())
        single_mean[str(drug)] = mat.mean(axis=0)
        single_meta_rows.append({"drug": str(drug), "category": str(group["category"].iloc[0]),
                                 "n_single_samples": int(len(group)),
                                 "sample_ids": ";".join(group["condition_id"].astype(str))})
    pd.DataFrame(single_meta_rows).to_csv(out / "single_drug_metadata.csv", index=False)
    pd.DataFrame(single_mean).T.to_csv(out / "single_drug_observed_response.csv")

    condition_ids: list[str] = []
    observed_rows: list[np.ndarray] = []
    cellot_pred_rows: list[np.ndarray] = []
    additive_rows: list[np.ndarray] = []
    metadata_rows = []
    for _, row in pair_meta.iterrows():
        condition_id = str(row[args.condition_col])
        drug_a = str(row[args.drug_a_col])
        drug_b = str(row[args.drug_b_col])
        if drug_a not in single_mean or drug_b not in single_mean:
            continue
        observed, _, _ = cell_matched_response(adata, condition_id, control_indices, args.condition_col,
                                               args.batch_col, args.cell_type_col, rng)
        target_indices = np.where(obs[args.condition_col].astype(str).to_numpy() == condition_id)[0]
        ctrl_indices = matched_control_indices(obs, target_indices, control_indices, args.batch_col,
                                               args.cell_type_col, rng)
        z = z_all[ctrl_indices]
        base = decode(ae, z, device)
        disp_a = decode(ae, transport_latent(maps[drug_a], z, device, args.batch_size), device) - base
        disp_b = decode(ae, transport_latent(maps[drug_b], z, device, args.batch_size), device) - base
        cellot_pred = (disp_a + disp_b).mean(axis=0)
        additive = single_mean[drug_a] + single_mean[drug_b]

        condition_ids.append(condition_id)
        observed_rows.append(observed)
        cellot_pred_rows.append(cellot_pred)
        additive_rows.append(additive)
        metadata_rows.append({
            "condition_id": condition_id, "drug_a": drug_a, "drug_b": drug_b,
            "category_a": str(row[args.category_a_col]), "category_b": str(row[args.category_b_col]),
            "category_pair": "|".join(sorted([str(row[args.category_a_col]), str(row[args.category_b_col])])),
            "combo_key": "|".join(sorted([drug_a, drug_b])),
        })

    if not condition_ids:
        raise ValueError("No held-out pair conditions could be scored")

    gene_names = list(map(str, adata.var_names))
    metadata = pd.DataFrame(metadata_rows)
    observed = np.vstack(observed_rows)
    cellot_pred = np.vstack(cellot_pred_rows)
    additive = np.vstack(additive_rows)

    pd.DataFrame(observed, index=condition_ids, columns=gene_names).to_csv(out / "observed_response.csv")
    pd.DataFrame(cellot_pred, index=condition_ids, columns=gene_names).to_csv(out / "predicted_response.csv")
    pd.DataFrame(observed - cellot_pred, index=condition_ids, columns=gene_names).to_csv(
        out / "prediction_residual_response.csv")
    pd.DataFrame(additive, index=condition_ids, columns=gene_names).to_csv(out / "additive_predicted_response.csv")
    metadata.to_csv(out / "prediction_conditions.csv", index=False)

    cellot_metrics = metrics_frame(condition_ids, observed, cellot_pred, metadata)
    additive_metrics = metrics_frame(condition_ids, observed, additive, metadata)
    cellot_metrics.to_csv(out / "prediction_metrics_by_condition.csv", index=False)
    additive_metrics.to_csv(out / "additive_metrics_by_condition.csv", index=False)
    top_residual_programs(condition_ids, gene_names, observed, cellot_pred, args.top_n).to_csv(
        out / "top_prediction_residual_programs.csv", index=False)

    summary_rows = [
        {"model": "cellot_single_drug_displacement_additive_all_pairs_heldout",
         **summarize_metrics(cellot_metrics, observed, cellot_pred)},
        {"model": "observed_single_drug_additive_baseline", **summarize_metrics(additive_metrics, observed, additive)},
    ]
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "prediction_metrics_summary.csv", index=False)

    run_summary = {
        "input": args.input,
        "output_dir": str(out),
        "cellot_comparison_mode": "autoencoder_latent_single_drug_cellot_maps_plus_additive_decoded_displacement",
        "device": str(device),
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "n_train_cells": int((split == "train").sum()),
        "n_validation_cells": int((split == "valid").sum()),
        "n_ood_cells": int((split == "ood").sum()),
        "n_single_drug_maps": int(len(maps)),
        "n_heldout_pairs_scored": int(len(condition_ids)),
        "autoencoder": {"latent_dim": args.ae_latent_dim, "hidden_units": list(args.ae_hidden_units),
                        "n_iters": args.ae_n_iters, "best_valid_loss": float(ae_best),
                        "elapsed_seconds": round(ae_seconds, 1)},
        "n_iters": int(args.n_iters),
        "n_inner_iters": int(args.n_inner_iters),
        "map_workers": int(args.map_workers),
        "maps_elapsed_seconds": round(maps_seconds, 1),
        "batch_size": int(args.batch_size),
        "seed": int(args.seed),
        "elapsed_seconds": round(time.time() - started, 1),
        "summary": summary_rows,
    }
    (out / "summary.json").write_text(json.dumps(clean_json(run_summary), indent=2) + "\n")
    print(json.dumps(clean_json(run_summary), indent=2))


if __name__ == "__main__":
    main()
