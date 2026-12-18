#!/usr/bin/env python3
"""Shared PerturbNet all-pairs benchmark implementation.

This uses PerturbNet's cell-state VAE and conditional invertible flow. The
official PerturbNet chemical tutorial uses a pretrained ChemicalVAE; both
datasets' local panels instead use a fixed, statistically external RDKit
Morgan fingerprint as the perturbation condition. Pair perturbations use the
sum of the two single-drug fingerprints, and batch/cell-type one-hot
covariates are appended to the conditioning vector.

VAE backend: the official TF1 ``perturbnet.data_vae.vae.VAE`` requires
``tensorflow``, which is unavailable in both the ``ping`` and ``ping-cpa``
envs. ``--vae-backend auto/official-tf1/torch`` falls
through to the TF1 VAE whenever it is importable and otherwise uses the local
``TorchVAE``. ``--device {auto,cpu,cuda}`` selects the device, and
``smiles_by_drug`` is an explicit parameter rather than a hardcoded dict
(matching ``drug_pair_chemcpa.py``/``drug_pair_biolord.py``'s convention).
``elapsed_seconds`` is always written to ``summary.json``; ``run_summary``
has no ``"method"`` label (unlike CPA/scGen/chemCPA/biolord).

``benchmarks/helpers/drug_pair_perturbnet_loco.py`` imports ``TorchVAE``/``make_vae``/
``covariate_matrix``/``fingerprint_conditions``/``make_flow_loader``/
``train_flow``/``predict_pair_response`` from this module directly.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pbmc"))
from pbmc_utils import choose_condition_cells, dense, standardize_train_features
from ping.metrics import clean_json
from ping.predict import (
    cell_matched_response,
    matched_control_indices,
    metrics_frame,
    summarize_metric_table as summarize_metrics,
    top_residual_programs,
)


class TorchVAE(nn.Module):
    """PyTorch VAE used when PerturbNet's TF1 VAE is unavailable."""

    def __init__(
        self,
        num_cells_train: int,
        x_dimension: int,
        z_dimension: int = 10,
        **kwargs,
    ) -> None:
        super().__init__()
        self.num_cells_train = num_cells_train
        self.x_dim = x_dimension
        self.z_dim = z_dimension
        self.learning_rate = float(kwargs.get("learning_rate", 1e-3))
        self.dropout_rate = float(kwargs.get("dropout_rate", 0.1))
        self.inflate_to_size1 = int(kwargs.get("inflate_size_1", 64))
        self.inflate_to_size2 = int(kwargs.get("inflate_size_2", 128))
        self.device = torch.device(kwargs.get("device", "cpu"))
        self.train_loss: list[float] = []
        self.valid_loss: list[float] = []

        self.encoder_body = nn.Sequential(
            nn.Linear(self.x_dim, self.inflate_to_size2),
            nn.BatchNorm1d(self.inflate_to_size2),
            nn.LeakyReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.inflate_to_size2, self.inflate_to_size1),
            nn.BatchNorm1d(self.inflate_to_size1),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
        )
        self.encoder_mu = nn.Linear(self.inflate_to_size1, self.z_dim)
        self.encoder_logvar = nn.Linear(self.inflate_to_size1, self.z_dim)
        self.decoder_body = nn.Sequential(
            nn.Linear(self.z_dim, self.inflate_to_size1),
            nn.BatchNorm1d(self.inflate_to_size1),
            nn.LeakyReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.inflate_to_size1, self.inflate_to_size2),
            nn.BatchNorm1d(self.inflate_to_size2),
            nn.LeakyReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.inflate_to_size2, self.x_dim),
        )
        self.to(self.device)

    def encode_torch(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encoder_body(x)
        return self.encoder_mu(hidden), self.encoder_logvar(hidden).clamp(min=-10.0, max=10.0)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        eps = torch.randn_like(mu)
        return mu + eps * torch.exp(0.5 * logvar)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode_torch(x)
        z = self.reparameterize(mu, logvar)
        return self.decoder_body(z), mu, logvar

    @staticmethod
    def vae_loss(recon: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        reconstruction = 0.5 * torch.sum((recon - x) ** 2, dim=1).mean()
        kl = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()
        return reconstruction + kl

    def _epoch_loss(self, data: np.ndarray, batch_size: int) -> float:
        self.eval()
        loader = DataLoader(torch.as_tensor(data.astype(np.float32)), batch_size=batch_size, shuffle=False)
        total = 0.0
        n = 0
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(self.device)
                recon, mu, logvar = self.forward(batch)
                loss = self.vae_loss(recon, batch, mu, logvar)
                total += float(loss.item()) * batch.shape[0]
                n += batch.shape[0]
        return float(total / max(n, 1))

    def train_np(
        self,
        train_data,
        use_validation=False,
        valid_data=None,
        n_epochs=25,
        batch_size=128,
        early_stop_limit=20,
        threshold=1e-4,
        shuffle=True,
        **_,
    ) -> None:
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        tensor = torch.as_tensor(train_data.astype(np.float32))
        loader = DataLoader(TensorDataset(tensor), batch_size=batch_size, shuffle=shuffle)
        best_valid = np.inf
        patience_left = early_stop_limit

        for epoch in range(1, n_epochs + 1):
            self.train()
            total = 0.0
            n = 0
            for (batch,) in loader:
                batch = batch.to(self.device)
                recon, mu, logvar = self.forward(batch)
                loss = self.vae_loss(recon, batch, mu, logvar)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), 5.0)
                optimizer.step()
                total += float(loss.item()) * batch.shape[0]
                n += batch.shape[0]
            train_loss = float(total / max(n, 1))
            valid_loss = self._epoch_loss(valid_data, batch_size) if use_validation and valid_data is not None else 0.0
            self.train_loss.append(train_loss)
            self.valid_loss.append(valid_loss)

            if use_validation and epoch > 1:
                if best_valid - valid_loss > threshold:
                    best_valid = valid_loss
                    patience_left = early_stop_limit
                else:
                    patience_left -= 1
                    if patience_left <= 0:
                        break
            elif use_validation:
                best_valid = min(best_valid, valid_loss)

    def encode_mean(self, x_data) -> np.ndarray:
        self.eval()
        x = torch.as_tensor(x_data.astype(np.float32), device=self.device)
        rows = []
        with torch.no_grad():
            for start in range(0, x.shape[0], 4096):
                mu, _ = self.encode_torch(x[start : start + 4096])
                rows.append(mu.cpu().numpy())
        return np.vstack(rows).astype(np.float32)

    def decode(self, z) -> np.ndarray:
        self.eval()
        z_tensor = torch.as_tensor(z.astype(np.float32), device=self.device)
        rows = []
        with torch.no_grad():
            for start in range(0, z_tensor.shape[0], 4096):
                rows.append(self.decoder_body(z_tensor[start : start + 4096]).cpu().numpy())
        return np.vstack(rows).astype(np.float32)


def make_vae(args: argparse.Namespace, train_x: np.ndarray, valid_x: np.ndarray, device: torch.device):
    kwargs = {
        "num_cells_train": train_x.shape[0],
        "x_dimension": train_x.shape[1],
        "z_dimension": args.n_latent,
        "learning_rate": args.vae_learning_rate,
        "inflate_size_1": args.vae_hidden_1,
        "inflate_size_2": args.vae_hidden_2,
        "dropout_rate": 0.1,
        "device": str(device),
    }
    if args.vae_backend in ("auto", "official-tf1"):
        try:
            from perturbnet.data_vae.vae import VAE

            return VAE(**kwargs), "official-tf1"
        except Exception as exc:
            if args.vae_backend == "official-tf1":
                raise
            print(f"PerturbNet TF1 VAE unavailable ({type(exc).__name__}: {exc}); using PyTorch VAE fallback.", flush=True)
    return TorchVAE(**kwargs), "torch"


def covariate_matrix(obs: pd.DataFrame, args: argparse.Namespace, cov_maps: dict[str, dict[str, int]]) -> np.ndarray:
    cols = []
    for col in [args.cell_type_col, args.batch_col]:
        mapping = cov_maps[col]
        mat = np.zeros((len(obs), len(mapping)), dtype=np.float32)
        values = obs[col].astype(str).to_numpy()
        for i, value in enumerate(values):
            mat[i, mapping[value]] = 1.0
        cols.append(mat)
    return np.concatenate(cols, axis=1).astype(np.float32)


def fingerprint_conditions(drug_all: np.ndarray, fingerprints: np.ndarray) -> np.ndarray:
    return drug_all @ fingerprints


def make_flow_loader(
    latent: np.ndarray,
    conditions: np.ndarray,
    indices: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    tensors = [
        torch.as_tensor(latent[indices].astype(np.float32)),
        torch.as_tensor(conditions[indices].astype(np.float32)),
    ]
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle)


def flow_nll(sample: torch.Tensor, logdet: torch.Tensor) -> torch.Tensor:
    if sample.ndim == 2:
        sample = sample[:, :, None, None]
    return 0.5 * torch.sum(sample.pow(2), dim=(1, 2, 3)).mean() - logdet.mean()


def evaluate_flow(flow: torch.nn.Module, loader: DataLoader, device: torch.device) -> float:
    flow.eval()
    losses = []
    n = 0
    with torch.no_grad():
        for latent, condition in loader:
            latent = latent.to(device)
            condition = condition.to(device)
            z, logdet = flow(latent[:, :, None, None], condition)
            loss = flow_nll(z, logdet)
            losses.append(float(loss.item()) * latent.shape[0])
            n += latent.shape[0]
    return float(np.sum(losses) / max(n, 1))


def train_flow(
    flow: torch.nn.Module,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[list[dict[str, float]], dict[str, torch.Tensor] | None, float]:
    optimizer = torch.optim.Adam(flow.parameters(), lr=args.flow_learning_rate, betas=(0.5, 0.9), amsgrad=True)
    history = []
    best_valid = np.inf
    best_state = None
    patience_left = args.patience
    for epoch in range(1, args.flow_epochs + 1):
        flow.train()
        losses = []
        for latent, condition in train_loader:
            latent = latent.to(device)
            condition = condition.to(device)
            z, logdet = flow(latent[:, :, None, None], condition)
            loss = flow_nll(z, logdet)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(flow.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.item()))
        train_loss = float(np.mean(losses)) if losses else float("nan")
        valid_loss = evaluate_flow(flow, valid_loader, device) if len(valid_loader.dataset) else float("nan")
        history.append({"epoch": epoch, "train_nll": train_loss, "valid_nll": valid_loss})
        if epoch % 5 == 0 or epoch == 1:
            print(f"flow_epoch={epoch} train_nll={train_loss:.4f} valid_nll={valid_loss:.4f}", flush=True)
        if np.isfinite(valid_loss) and valid_loss < best_valid:
            best_valid = valid_loss
            best_state = {k: v.detach().cpu().clone() for k, v in flow.state_dict().items()}
            patience_left = args.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break
    return history, best_state, best_valid


def predict_pair_response(
    flow: torch.nn.Module,
    vae,
    adata: ad.AnnData,
    condition_id: str,
    pair_fingerprint: np.ndarray,
    control_indices: np.ndarray,
    cov_all: np.ndarray,
    args: argparse.Namespace,
    rng: np.random.Generator,
    device: torch.device,
) -> np.ndarray:
    flow.eval()
    target_indices = np.where(adata.obs[args.condition_col].astype(str).to_numpy() == condition_id)[0]
    ctrl_indices = matched_control_indices(adata.obs, target_indices, control_indices, args.batch_col, args.cell_type_col, rng)
    control = dense(adata.X[ctrl_indices]).astype(np.float32)
    cond = np.concatenate(
        [np.repeat(pair_fingerprint[None, :], len(ctrl_indices), axis=0), cov_all[ctrl_indices]],
        axis=1,
    ).astype(np.float32)
    with torch.no_grad():
        sampled_latent = flow.sample(torch.as_tensor(cond, dtype=torch.float32, device=device)).squeeze(-1).squeeze(-1)
        predicted = vae.decode(sampled_latent.cpu().numpy())
    return predicted.mean(axis=0) - control.mean(axis=0)


def run_perturbnet_benchmark(args: argparse.Namespace, smiles_by_drug: dict[str, str]) -> None:
    from drug_pair_chemcpa import assign_splits, drug_matrix, morgan_fingerprints

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    sys.path.insert(0, str(Path("external/PerturbNet-main").resolve()))
    from perturbnet.net2net.modules.flow.flatflow import ConditionalFlatCouplingFlow

    rng = np.random.default_rng(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    adata = ad.read_h5ad(args.input)
    adata.obs_names_make_unique()
    if args.cells_per_condition > 0:
        keep = choose_condition_cells(adata.obs, args.condition_col, args.cells_per_condition, args.seed)
        adata = adata[keep].copy()

    for col in [
        args.condition_col,
        args.batch_col,
        args.cell_type_col,
        args.panel_role_col,
        args.drug_a_col,
        args.drug_b_col,
        args.category_a_col,
        args.category_b_col,
    ]:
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
    adata.obs["perturbnet_split"] = adata.obs["chemcpa_split"].astype(str)
    response_scale = standardize_train_features(adata, out, "perturbnet_split")

    singles_obs = adata.obs.loc[adata.obs[args.panel_role_col] == "single"].copy()
    drugs = sorted(set(singles_obs[args.drug_a_col].astype(str)))
    for drug in drugs:
        if drug not in smiles_by_drug:
            raise ValueError(f"Missing SMILES for drug {drug!r}")
    drug_to_idx = {drug: i for i, drug in enumerate(drugs)}
    pd.DataFrame({"drug": drugs, "smiles": [smiles_by_drug[d] for d in drugs]}).to_csv(out / "drug_smiles.csv", index=False)
    fingerprints = morgan_fingerprints(drugs, smiles_by_drug, args.fingerprint_bits)
    pd.DataFrame(fingerprints, index=drugs).to_csv(out / "drug_morgan_fingerprints.csv")

    cov_maps = {
        args.cell_type_col: {x: i for i, x in enumerate(sorted(adata.obs[args.cell_type_col].astype(str).unique()))},
        args.batch_col: {x: i for i, x in enumerate(sorted(adata.obs[args.batch_col].astype(str).unique()))},
    }
    (out / "covariate_maps.json").write_text(json.dumps(cov_maps, indent=2) + "\n")

    drug_all = drug_matrix(adata.obs, args, drug_to_idx)
    fp_all = fingerprint_conditions(drug_all, fingerprints)
    cov_all = covariate_matrix(adata.obs, args, cov_maps)
    condition_all = np.concatenate([fp_all, cov_all], axis=1).astype(np.float32)

    split = adata.obs["perturbnet_split"].astype(str).to_numpy()
    train_idx = np.where(split == "train")[0]
    valid_idx = np.where(split == "valid")[0]

    train_x = dense(adata.X[train_idx]).astype(np.float32)
    valid_x = dense(adata.X[valid_idx]).astype(np.float32)
    vae, vae_backend = make_vae(args, train_x, valid_x, device)
    vae.train_np(
        train_data=train_x,
        use_validation=len(valid_idx) > 0,
        valid_data=valid_x if len(valid_idx) > 0 else None,
        n_epochs=args.vae_epochs,
        batch_size=args.batch_size,
        early_stop_limit=args.patience,
        threshold=1e-4,
        verbose=False,
    )
    pd.DataFrame(
        {
            "epoch": np.arange(1, len(vae.train_loss) + 1),
            "train_loss": vae.train_loss,
            "valid_loss": vae.valid_loss,
        }
    ).to_csv(out / "vae_training_history.csv", index=False)

    latent_all = vae.encode_mean(dense(adata.X).astype(np.float32)).astype(np.float32)
    flow = ConditionalFlatCouplingFlow(
        conditioning_dim=condition_all.shape[1],
        embedding_dim=args.n_latent,
        conditioning_depth=args.flow_conditioning_depth,
        conditioning_hidden_dim=args.flow_conditioning_width,
        n_flows=args.flow_blocks,
        in_channels=args.n_latent,
        hidden_dim=args.flow_hidden_width,
        hidden_depth=args.flow_hidden_depth,
        activation="none",
        conditioner_use_bn=True,
    ).to(device)
    train_loader = make_flow_loader(latent_all, condition_all, train_idx, args.batch_size, shuffle=True)
    valid_loader = make_flow_loader(latent_all, condition_all, valid_idx, args.batch_size, shuffle=False)
    flow_history, best_state, best_valid = train_flow(flow, train_loader, valid_loader, args, device)
    if best_state is not None:
        flow.load_state_dict(best_state)
    pd.DataFrame(flow_history).to_csv(out / "flow_training_history.csv", index=False)

    control_indices = np.where(adata.obs[args.panel_role_col].astype(str).to_numpy() == "control")[0]
    singles = (
        adata.obs.loc[
            adata.obs[args.panel_role_col] == "single",
            [args.condition_col, args.drug_a_col, args.category_a_col],
        ]
        .drop_duplicates(args.condition_col)
        .copy()
    )
    single_rows = []
    for condition_id in singles[args.condition_col].astype(str):
        response, _, _ = cell_matched_response(adata, condition_id, control_indices, args.condition_col, args.batch_col, args.cell_type_col, rng)
        response = response * response_scale
        drug = str(singles.loc[singles[args.condition_col].astype(str) == condition_id, args.drug_a_col].iloc[0])
        category = str(singles.loc[singles[args.condition_col].astype(str) == condition_id, args.category_a_col].iloc[0])
        single_rows.append({"condition_id": condition_id, "drug": drug, "category": category, "response": response})
    single_df = pd.DataFrame(single_rows)
    single_mean = {}
    single_meta_rows = []
    for drug, group in single_df.groupby("drug", observed=False):
        mat = np.vstack(group["response"].to_numpy())
        single_mean[str(drug)] = mat.mean(axis=0)
        single_meta_rows.append(
            {
                "drug": str(drug),
                "category": str(group["category"].iloc[0]),
                "n_single_samples": int(len(group)),
                "sample_ids": ";".join(group["condition_id"].astype(str)),
            }
        )
    pd.DataFrame(single_meta_rows).to_csv(out / "single_drug_metadata.csv", index=False)
    pd.DataFrame(single_mean).T.to_csv(out / "single_drug_observed_response.csv")

    condition_ids: list[str] = []
    observed_rows: list[np.ndarray] = []
    perturbnet_pred_rows: list[np.ndarray] = []
    additive_rows: list[np.ndarray] = []
    metadata_rows = []
    for _, row in pair_meta.iterrows():
        condition_id = str(row[args.condition_col])
        drug_a = str(row[args.drug_a_col])
        drug_b = str(row[args.drug_b_col])
        if drug_a not in single_mean or drug_b not in single_mean:
            continue
        observed, _, _ = cell_matched_response(adata, condition_id, control_indices, args.condition_col, args.batch_col, args.cell_type_col, rng)
        observed = observed * response_scale
        pair_drugs = np.zeros(len(drugs), dtype=np.float32)
        pair_drugs[drug_to_idx[drug_a]] = 1.0
        pair_drugs[drug_to_idx[drug_b]] = 1.0
        pair_fingerprint = pair_drugs @ fingerprints
        perturbnet_pred = predict_pair_response(
            flow, vae, adata, condition_id, pair_fingerprint, control_indices, cov_all, args, rng, device
        )
        perturbnet_pred = perturbnet_pred * response_scale
        additive = single_mean[drug_a] + single_mean[drug_b]

        condition_ids.append(condition_id)
        observed_rows.append(observed)
        perturbnet_pred_rows.append(perturbnet_pred)
        additive_rows.append(additive)
        metadata_rows.append(
            {
                "condition_id": condition_id,
                "drug_a": drug_a,
                "drug_b": drug_b,
                "category_a": str(row[args.category_a_col]),
                "category_b": str(row[args.category_b_col]),
                "category_pair": "|".join(sorted([str(row[args.category_a_col]), str(row[args.category_b_col])])),
                "combo_key": "|".join(sorted([drug_a, drug_b])),
            }
        )

    if not condition_ids:
        raise ValueError("No held-out pair conditions could be scored")

    program_names = list(map(str, adata.var_names))
    metadata = pd.DataFrame(metadata_rows)
    observed = np.vstack(observed_rows)
    perturbnet_pred = np.vstack(perturbnet_pred_rows)
    additive = np.vstack(additive_rows)

    pd.DataFrame(observed, index=condition_ids, columns=program_names).to_csv(out / "observed_response.csv")
    pd.DataFrame(perturbnet_pred, index=condition_ids, columns=program_names).to_csv(out / "predicted_response.csv")
    pd.DataFrame(observed - perturbnet_pred, index=condition_ids, columns=program_names).to_csv(
        out / "prediction_residual_response.csv"
    )
    pd.DataFrame(additive, index=condition_ids, columns=program_names).to_csv(out / "additive_predicted_response.csv")
    metadata.to_csv(out / "prediction_conditions.csv", index=False)

    perturbnet_metrics = metrics_frame(condition_ids, observed, perturbnet_pred, metadata)
    additive_metrics = metrics_frame(condition_ids, observed, additive, metadata)
    perturbnet_metrics.to_csv(out / "prediction_metrics_by_condition.csv", index=False)
    additive_metrics.to_csv(out / "additive_metrics_by_condition.csv", index=False)
    top_residual_programs(condition_ids, program_names, observed, perturbnet_pred, args.top_n).to_csv(
        out / "top_prediction_residual_programs.csv", index=False
    )

    summary_rows = [
        {"model": "perturbnet_rdkit_cinn_all_pairs_heldout", **summarize_metrics(perturbnet_metrics, observed, perturbnet_pred)},
        {"model": "observed_single_drug_additive_baseline", **summarize_metrics(additive_metrics, observed, additive)},
    ]
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "prediction_metrics_summary.csv", index=False)

    run_summary = {
        "input": args.input,
        "output_dir": str(out),
        "condition_representation": "summed_rdkit_morgan_fingerprint_plus_covariates",
        "vae_backend": vae_backend,
        "n_cells": int(adata.n_obs),
        "n_programs": int(adata.n_vars),
        "n_train_cells": int(len(train_idx)),
        "n_validation_cells": int(len(valid_idx)),
        "n_ood_cells": int((adata.obs["perturbnet_split"] == "ood").sum()),
        "n_heldout_pairs_scored": int(len(condition_ids)),
        "vae_epochs_run": int(len(vae.train_loss)),
        "flow_epochs_run": int(len(flow_history)),
        "batch_size": int(args.batch_size),
        "n_latent": int(args.n_latent),
        "fingerprint_bits": int(args.fingerprint_bits),
        "best_flow_validation_nll": float(best_valid),
        "elapsed_seconds": round(time.time() - started, 1),
        "summary": summary_rows,
    }
    (out / "summary.json").write_text(json.dumps(clean_json(run_summary), indent=2) + "\n")
    print(json.dumps(clean_json(run_summary), indent=2))
