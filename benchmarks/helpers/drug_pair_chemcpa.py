#!/usr/bin/env python3
"""Shared chemCPA-style drug-pair prediction benchmark implementation.

Called by ``benchmarks/pbmc/run_chemcpa_pbmc_drug_panel.py``.

Uses chemCPA's ComPert model with fixed RDKit Morgan fingerprints as drug
embeddings. Mirrors the CPA/scGen runs: train on controls and single-drug
cells, hold out all pair cells, predict held-out pair program-score
responses from matched control cells, and score condition-level responses
in the same program basis.

Choices:
  - ``--device`` selects the training/inference device (auto/cpu/cuda).
  - ``drug_matrix`` only sets a one-hot entry for drugs present in
    ``drug_to_idx`` (built from single-drug conditions only). In PBMC
    every drug also has a single-role condition, so every row is complete.
  - ``covariate_cols`` only includes the cell-type column when it actually
    varies (a constant cell type makes the adversary head degenerate).
  - ``elapsed_seconds`` timing is always written to ``summary.json``.

SMILES source is left to the caller: pass an explicit ``smiles_by_drug``
dict (PBMC's own hardcoded 12-drug dict).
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
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pbmc"))
from pbmc_utils import clean_json, standardize_train_features
from drug_pair_cpa import (
    choose_condition_cells,
    cell_matched_response,
    dense,
    matched_control_indices,
    metrics_frame,
    summarize_metrics,
    top_residual_programs,
)


def assign_splits(adata: ad.AnnData, args: argparse.Namespace, heldout_pairs: set[str]) -> None:
    rng = np.random.default_rng(args.seed)
    split = np.full(adata.n_obs, "train", dtype=object)
    pair_mask = adata.obs[args.condition_col].astype(str).isin(heldout_pairs).to_numpy()
    split[pair_mask] = "ood"
    trainable = np.where(~pair_mask)[0]
    n_valid = int(round(args.validation_fraction * len(trainable)))
    if n_valid > 0:
        valid_idx = rng.choice(trainable, size=n_valid, replace=False)
        split[valid_idx] = "valid"
    adata.obs["chemcpa_split"] = pd.Categorical(split, categories=["train", "valid", "ood"])


def morgan_fingerprints(drugs: list[str], smiles_by_drug: dict[str, str], n_bits: int) -> np.ndarray:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem

    fps = []
    for drug in drugs:
        smiles = smiles_by_drug.get(drug)
        if smiles is None:
            raise ValueError(f"Missing SMILES for drug {drug!r}")
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"RDKit could not parse SMILES for {drug!r}: {smiles}")
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=n_bits)
        arr = np.zeros((n_bits,), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp, arr)
        fps.append(arr)
    return np.vstack(fps).astype(np.float32)


def drug_matrix(obs: pd.DataFrame, args: argparse.Namespace, drug_to_idx: dict[str, int]) -> np.ndarray:
    mat = np.zeros((len(obs), len(drug_to_idx)), dtype=np.float32)
    roles = obs[args.panel_role_col].astype(str).to_numpy()
    drug_a = obs[args.drug_a_col].astype(str).to_numpy()
    drug_b = obs[args.drug_b_col].astype(str).to_numpy()
    for i, role in enumerate(roles):
        if role == "single":
            mat[i, drug_to_idx[drug_a[i]]] = 1.0
        elif role == "pair":
            if drug_a[i] in drug_to_idx:
                mat[i, drug_to_idx[drug_a[i]]] = 1.0
            if drug_b[i] in drug_to_idx:
                mat[i, drug_to_idx[drug_b[i]]] = 1.0
    return mat


def covariate_matrices(obs: pd.DataFrame, covariate_cols: list[str], maps: dict[str, dict[str, int]]) -> list[np.ndarray]:
    out = []
    for col in covariate_cols:
        mapping = maps[col]
        mat = np.zeros((len(obs), len(mapping)), dtype=np.float32)
        values = obs[col].astype(str).to_numpy()
        for i, value in enumerate(values):
            mat[i, mapping[value]] = 1.0
        out.append(mat)
    return out


def make_loader(
    adata: ad.AnnData,
    indices: np.ndarray,
    drug_all: np.ndarray,
    cov_all: list[np.ndarray],
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    tensors = [
        torch.as_tensor(dense(adata.X[indices]).astype(np.float32)),
        torch.as_tensor(drug_all[indices].astype(np.float32)),
    ]
    tensors.extend(torch.as_tensor(cov[indices].astype(np.float32)) for cov in cov_all)
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle)


def set_requires_grad(modules: list[torch.nn.Module], value: bool) -> None:
    for module in modules:
        for param in module.parameters():
            param.requires_grad_(value)


def adversary_loss(model, latent_basal, drugs, covariates):
    adv_drugs = model.loss_adversary_drugs(model.adversary_drugs(latent_basal), (drugs > 0).float())
    adv_covs = torch.tensor(0.0, device=latent_basal.device)
    for i, adv in enumerate(model.adversary_covariates):
        adv_covs = adv_covs + model.loss_adversary_covariates[i](adv(latent_basal), covariates[i].argmax(dim=1))
    return adv_drugs, adv_covs


def evaluate_reconstruction(model, loader, device: torch.device) -> float:
    losses = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            genes = batch[0].to(device)
            drugs = batch[1].to(device)
            covariates = [x.to(device) for x in batch[2:]]
            recon, _ = model.predict(genes=genes, drugs=drugs, covariates=covariates)
            dim = recon.shape[1] // 2
            mean = recon[:, :dim]
            var = recon[:, dim:]
            loss = model.loss_autoencoder(input=mean, target=genes, var=var)
            losses.append(float(loss.item()) * genes.shape[0])
    return float(np.sum(losses) / len(loader.dataset))


def predict_pair_response(
    model,
    adata: ad.AnnData,
    condition_id: str,
    drugs_row: np.ndarray,
    control_indices: np.ndarray,
    cov_all: list[np.ndarray],
    args: argparse.Namespace,
    rng: np.random.Generator,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    target_indices = np.where(adata.obs[args.condition_col].astype(str).to_numpy() == condition_id)[0]
    ctrl_indices = matched_control_indices(adata.obs, target_indices, control_indices, args.batch_col, args.cell_type_col, rng)
    control = dense(adata.X[ctrl_indices]).astype(np.float32)
    drugs = np.repeat(drugs_row[None, :], len(ctrl_indices), axis=0).astype(np.float32)
    covariates = [cov[ctrl_indices].astype(np.float32) for cov in cov_all]
    with torch.no_grad():
        recon, _ = model.predict(
            genes=torch.as_tensor(control, dtype=torch.float32, device=device),
            drugs=torch.as_tensor(drugs, dtype=torch.float32, device=device),
            covariates=[torch.as_tensor(c, dtype=torch.float32, device=device) for c in covariates],
        )
        dim = recon.shape[1] // 2
        predicted = recon[:, :dim].cpu().numpy()
    return predicted.mean(axis=0) - control.mean(axis=0)


def run_chemcpa_benchmark(args: argparse.Namespace, smiles_by_drug: dict[str, str]) -> None:
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    sys.path.insert(0, str(Path("external/chemCPA-main").resolve()))
    from chemCPA.model import ComPert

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
    response_scale = standardize_train_features(adata, out, "chemcpa_split")

    singles_obs = adata.obs.loc[adata.obs[args.panel_role_col] == "single"].copy()
    drugs = sorted(set(singles_obs[args.drug_a_col].astype(str)))
    drug_to_idx = {drug: i for i, drug in enumerate(drugs)}
    pd.DataFrame({"drug": drugs, "smiles": [smiles_by_drug[d] for d in drugs]}).to_csv(out / "drug_smiles.csv", index=False)
    fingerprints = morgan_fingerprints(drugs, smiles_by_drug, args.fingerprint_bits)
    pd.DataFrame(fingerprints, index=drugs).to_csv(out / "drug_morgan_fingerprints.csv")
    drug_embedding = torch.nn.Embedding.from_pretrained(torch.as_tensor(fingerprints, dtype=torch.float32), freeze=True)

    # Only include a covariate that actually varies -- see module docstring.
    covariate_cols = [args.batch_col]
    if adata.obs[args.cell_type_col].nunique() > 1:
        covariate_cols = [args.cell_type_col, args.batch_col]
    cov_maps = {
        col: {x: i for i, x in enumerate(sorted(adata.obs[col].astype(str).unique()))} for col in covariate_cols
    }
    (out / "covariate_maps.json").write_text(json.dumps(cov_maps, indent=2) + "\n")

    drug_all = drug_matrix(adata.obs, args, drug_to_idx)
    cov_all = covariate_matrices(adata.obs, covariate_cols, cov_maps)
    train_idx = np.where(adata.obs["chemcpa_split"].astype(str).to_numpy() == "train")[0]
    valid_idx = np.where(adata.obs["chemcpa_split"].astype(str).to_numpy() == "valid")[0]
    train_loader = make_loader(adata, train_idx, drug_all, cov_all, args.batch_size, shuffle=True)
    valid_loader = make_loader(adata, valid_idx, drug_all, cov_all, args.batch_size, shuffle=False)

    hparams = {
        "dim": args.n_latent,
        "dosers_width": args.doser_hidden_width,
        "dosers_depth": 1,
        "autoencoder_width": args.hidden_width,
        "autoencoder_depth": args.hidden_layers,
        "adversary_width": args.adversary_width,
        "adversary_depth": args.adversary_layers,
        "reg_adversary": args.reg_adversary,
        "reg_adversary_cov": args.reg_adversary_cov,
        "penalty_adversary": 0.0,
        "autoencoder_lr": args.learning_rate,
        "adversary_lr": args.adversary_learning_rate,
        "dosers_lr": args.learning_rate,
        "autoencoder_wd": args.weight_decay,
        "adversary_wd": args.weight_decay,
        "dosers_wd": args.weight_decay,
        "adversary_steps": args.adversary_steps,
        "step_size_lr": 45,
        "embedding_encoder_width": args.hidden_width,
        "embedding_encoder_depth": 1,
        "batch_size": args.batch_size,
    }
    model = ComPert(
        num_genes=adata.n_vars,
        num_drugs=len(drugs),
        num_covariates=[len(cov_maps[col]) for col in covariate_cols],
        device=str(device),
        seed=args.seed,
        patience=args.patience,
        doser_type="logsigm",
        decoder_activation="linear",
        hparams=hparams,
        drug_embeddings=drug_embedding,
        use_drugs_idx=False,
        enable_cpa_mode=False,
    ).to(device)

    ae_modules = [model.encoder, model.decoder, model.drug_embedding_encoder, model.covariates_embeddings]
    adv_modules = [model.adversary_drugs, model.adversary_covariates]
    optimizer_ae = torch.optim.Adam(
        [p for module in ae_modules for p in module.parameters()],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    optimizer_doser = torch.optim.Adam(model.dosers.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    optimizer_adv = torch.optim.Adam(
        [p for module in adv_modules for p in module.parameters()],
        lr=args.adversary_learning_rate,
        weight_decay=args.weight_decay,
    )

    history = []
    best_valid = np.inf
    best_state = None
    patience_left = args.patience
    global_step = 0
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        train_losses = []
        for batch in train_loader:
            genes = batch[0].to(device)
            drugs_batch = batch[1].to(device)
            covariates = [x.to(device) for x in batch[2:]]

            if global_step % args.adversary_steps == 0:
                set_requires_grad(ae_modules + [model.dosers], False)
                set_requires_grad(adv_modules, True)
                optimizer_adv.zero_grad(set_to_none=True)
                recon, _, (latent_basal, _, _) = model.predict(
                    genes=genes, drugs=drugs_batch, covariates=covariates, return_latent_basal=True
                )
                adv_drug_loss, adv_cov_loss = adversary_loss(model, latent_basal.detach(), drugs_batch, covariates)
                loss = adv_drug_loss + adv_cov_loss
                loss.backward()
                optimizer_adv.step()
            else:
                set_requires_grad(ae_modules + [model.dosers], True)
                set_requires_grad(adv_modules, False)
                optimizer_ae.zero_grad(set_to_none=True)
                optimizer_doser.zero_grad(set_to_none=True)
                recon, _, (latent_basal, _, _) = model.predict(
                    genes=genes, drugs=drugs_batch, covariates=covariates, return_latent_basal=True
                )
                dim = recon.shape[1] // 2
                mean = recon[:, :dim]
                var = recon[:, dim:]
                recon_loss = model.loss_autoencoder(input=mean, target=genes, var=var)
                adv_drug_loss, adv_cov_loss = adversary_loss(model, latent_basal, drugs_batch, covariates)
                loss = recon_loss - args.reg_adversary * adv_drug_loss - args.reg_adversary_cov * adv_cov_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer_ae.step()
                optimizer_doser.step()
                train_losses.append(float(recon_loss.item()))
            global_step += 1

        valid_loss = evaluate_reconstruction(model, valid_loader, device) if len(valid_idx) else float("nan")
        train_loss = float(np.mean(train_losses)) if train_losses else float("nan")
        history.append({"epoch": epoch, "train_reconstruction_loss": train_loss, "valid_reconstruction_loss": valid_loss})
        if epoch % 5 == 0 or epoch == 1:
            print(f"epoch={epoch} train_recon={train_loss:.4f} valid_recon={valid_loss:.4f}", flush=True)
        if np.isfinite(valid_loss) and valid_loss < best_valid:
            best_valid = valid_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_left = args.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    pd.DataFrame(history).to_csv(out / "training_history.csv", index=False)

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
    chemcpa_pred_rows: list[np.ndarray] = []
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
        chemcpa_pred = predict_pair_response(model, adata, condition_id, pair_drugs, control_indices, cov_all, args, rng, device)
        chemcpa_pred = chemcpa_pred * response_scale
        additive = single_mean[drug_a] + single_mean[drug_b]

        condition_ids.append(condition_id)
        observed_rows.append(observed)
        chemcpa_pred_rows.append(chemcpa_pred)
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
    chemcpa_pred = np.vstack(chemcpa_pred_rows)
    additive = np.vstack(additive_rows)

    pd.DataFrame(observed, index=condition_ids, columns=program_names).to_csv(out / "observed_response.csv")
    pd.DataFrame(chemcpa_pred, index=condition_ids, columns=program_names).to_csv(out / "predicted_response.csv")
    pd.DataFrame(observed - chemcpa_pred, index=condition_ids, columns=program_names).to_csv(
        out / "prediction_residual_response.csv"
    )
    pd.DataFrame(additive, index=condition_ids, columns=program_names).to_csv(out / "additive_predicted_response.csv")
    metadata.to_csv(out / "prediction_conditions.csv", index=False)

    chemcpa_metrics = metrics_frame(condition_ids, observed, chemcpa_pred, metadata)
    additive_metrics = metrics_frame(condition_ids, observed, additive, metadata)
    chemcpa_metrics.to_csv(out / "prediction_metrics_by_condition.csv", index=False)
    additive_metrics.to_csv(out / "additive_metrics_by_condition.csv", index=False)
    top_residual_programs(condition_ids, program_names, observed, chemcpa_pred, args.top_n).to_csv(
        out / "top_prediction_residual_programs.csv", index=False
    )

    summary_rows = [
        {"model": "chemcpa_rdkit_all_pairs_heldout", **summarize_metrics(chemcpa_metrics, observed, chemcpa_pred)},
        {"model": "observed_single_drug_additive_baseline", **summarize_metrics(additive_metrics, observed, additive)},
    ]
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "prediction_metrics_summary.csv", index=False)

    run_summary = {
        "input": args.input,
        "output_dir": str(out),
        "n_cells": int(adata.n_obs),
        "n_programs": int(adata.n_vars),
        "n_train_cells": int(len(train_idx)),
        "n_validation_cells": int(len(valid_idx)),
        "n_ood_cells": int((adata.obs["chemcpa_split"] == "ood").sum()),
        "n_heldout_pairs_scored": int(len(condition_ids)),
        "max_epochs": int(args.max_epochs),
        "batch_size": int(args.batch_size),
        "n_latent": int(args.n_latent),
        "fingerprint_bits": int(args.fingerprint_bits),
        "best_validation_reconstruction_loss": float(best_valid),
        "elapsed_seconds": round(time.time() - started, 1),
        "summary": summary_rows,
    }
    (out / "summary.json").write_text(json.dumps(clean_json(run_summary), indent=2) + "\n")
    print(json.dumps(clean_json(run_summary), indent=2))
