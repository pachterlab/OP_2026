#!/usr/bin/env python3
"""Run chemCPA on the full PBMC drug-profiling new-drug benchmark.

This is the chemCPA analogue of PING's new-drug descriptor benchmark
(run_ping_new_drug_pbmc.py). It trains a
single ComPert model on controls, observed single-drug conditions, and observed
pair conditions that do not involve held-out drugs. It then predicts responses
for held-out drugs from matched control cells using fixed Morgan fingerprints as
the chemCPA drug embedding.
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

from pbmc_utils import select_heldout_drugs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "helpers"))
from scenario_summaries import role_groups, summary_rows as scenario_summary_rows  # noqa: E402
from run_cpa_pbmc_drug_panel import (
    dense,
    choose_condition_cells,
    matched_control_indices,
    metrics_frame,
    top_residual_programs,
)
from run_chemcpa_pbmc_drug_panel import (
    adversary_loss,
    clean_json,
    covariate_matrices,
    drug_matrix,
    evaluate_reconstruction,
    make_loader,
    set_requires_grad,
    standardize_train_features,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/drug_profiling_raw_counts.h5ad")
    parser.add_argument(
        "--metadata",
        default="pbmc_drug_profiling_descriptor_inputs/full_panel_descriptor_metadata.csv",
    )
    parser.add_argument(
        "--fingerprints",
        default="pbmc_drug_profiling_descriptor_inputs/drug_morgan_fingerprints.csv",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--condition-col", default="condition_id")
    parser.add_argument("--metadata-condition-col", default="sample_id")
    parser.add_argument("--batch-col", default="batch_match")
    parser.add_argument("--cell-type-col", default="cell_type_coarse")
    parser.add_argument("--panel-role-col", default="panel_role")
    parser.add_argument("--drug-a-col", default="drug_a")
    parser.add_argument("--drug-b-col", default="drug_b")
    parser.add_argument("--category-a-col", default="drug_category_a")
    parser.add_argument("--category-b-col", default="drug_category_b")
    parser.add_argument(
        "--heldout-drugs-file",
        default="",
        help="CSV with 'heldout_drug' column to enforce a fixed split (e.g. from run_ping_new_drug_pbmc.py). "
             "Takes precedence over --heldout-drugs and auto-selection.",
    )
    parser.add_argument(
        "--heldout-drugs",
        default="",
        help="Comma-separated drug names to hold out. If omitted, a deterministic one-fold split is selected.",
    )
    parser.add_argument("--n-heldout-drugs", type=int, default=20)
    parser.add_argument(
        "--n-heldout-pair-drugs",
        type=int,
        default=6,
        help=(
            "Pair-panel drugs to hold out (of 12 total), giving scenario-B (held-out + known partner) and "
            "scenario-C (two held-out drugs) conditions. Takes precedence over --anchor-pair-drug when > "
            "0."
        ),
    )
    parser.add_argument(
        "--anchor-pair-drug",
        default="auto",
        help=(
            "Single-drug alternative to --n-heldout-pair-drugs (only used when the latter is 0). 'auto' "
            "for the highest-degree pair drug, 'none' to hold out only non-pair drugs."
        ),
    )
    parser.add_argument("--cells-per-condition", type=int, default=40)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--n-latent", type=int, default=32)
    parser.add_argument("--hidden-width", type=int, default=128)
    parser.add_argument("--hidden-layers", type=int, default=2)
    parser.add_argument("--adversary-width", type=int, default=64)
    parser.add_argument("--adversary-layers", type=int, default=2)
    parser.add_argument("--doser-hidden-width", type=int, default=64)
    parser.add_argument(
        "--doser-type",
        default="none",
        choices=["none", "logsigm", "sigm"],
        help="chemCPA dose transform. 'none' avoids untrained held-out-drug dose parameters at one fixed dose.",
    )
    parser.add_argument("--reg-adversary", type=float, default=0.1)
    parser.add_argument("--reg-adversary-cov", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--adversary-learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--adversary-steps", type=int, default=3)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Training/inference device. 'auto' uses CUDA if available, else CPU.",
    )
    return parser.parse_args()


def read_fingerprints(path: str | Path) -> pd.DataFrame:
    fingerprints = pd.read_csv(path, index_col=0)
    fingerprints.index = fingerprints.index.astype(str)
    fingerprints.columns = fingerprints.columns.astype(str)
    fingerprints = fingerprints.apply(pd.to_numeric).astype(np.float32)
    if fingerprints.index.has_duplicates:
        duplicated = fingerprints.index[fingerprints.index.duplicated()].unique().tolist()
        raise ValueError(f"Drug fingerprint matrix has duplicate rows: {duplicated[:10]}")
    return fingerprints


def read_metadata(args: argparse.Namespace, fingerprints: pd.DataFrame) -> pd.DataFrame:
    metadata = pd.read_csv(args.metadata).fillna("")
    for col in [
        args.metadata_condition_col,
        args.panel_role_col,
        args.drug_a_col,
        args.drug_b_col,
        args.category_a_col,
        args.category_b_col,
    ]:
        if col not in metadata:
            raise ValueError(f"Missing required metadata column {col!r}")
        metadata[col] = metadata[col].astype(str)

    metadata = metadata[metadata[args.panel_role_col].isin(["control", "single", "pair"])].copy()
    descriptor_drugs = set(fingerprints.index.astype(str))

    def has_descriptors(row: pd.Series) -> bool:
        role = str(row[args.panel_role_col])
        if role == "control":
            return True
        if role == "single":
            return str(row[args.drug_a_col]) in descriptor_drugs
        if role == "pair":
            return str(row[args.drug_a_col]) in descriptor_drugs and str(row[args.drug_b_col]) in descriptor_drugs
        return False

    metadata = metadata[metadata.apply(has_descriptors, axis=1)].copy()
    if metadata[args.metadata_condition_col].duplicated().any():
        duplicated = metadata.loc[
            metadata[args.metadata_condition_col].duplicated(), args.metadata_condition_col
        ].head(10).tolist()
        raise ValueError(f"Metadata condition ids are not unique: {duplicated}")
    return metadata


def derive_missing_obs_columns(obs: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    """Derive condition_id/batch_match from the raw panel h5ad's own
    columns (sample_batch/batch/CD3), matching
    prepare_pbmc_full_ping_program_scores.py's add_output_metadata() exactly.
    drug_profiling_raw_counts.h5ad does not go through that
    program-score-generation step and so lacks its derived obs columns. A
    no-op (returns obs unchanged) when the target columns already exist."""
    out = obs.copy()
    if args.condition_col not in out and "sample_batch" in out:
        out[args.condition_col] = out["sample_batch"].astype(str).to_numpy()
    if args.batch_col not in out and "batch" in out and "CD3" in out:
        cd3_numeric = pd.to_numeric(out["CD3"], errors="coerce").fillna(0.0)
        cd3_binary = np.where(cd3_numeric.to_numpy() > 0, "CD3pos", "CD3neg")
        out[args.batch_col] = out["batch"].astype(str).to_numpy() + "_" + cd3_binary
    return out


def normalize_raw_counts(adata: ad.AnnData, target_sum: float | None) -> ad.AnnData:
    """Library-size-normalize + log1p raw UMI counts in place, preserving the
    original raw counts in ``adata.layers["counts"]`` first.

    ``drug_profiling_raw_counts.h5ad`` has raw integer counts directly in
    ``.X`` with no pre-applied normalization and no ``layers["counts"]`` --
    unlike ``pbmc_drug_panel_cd3.h5ad``, whose ``.X`` is already
    log1p(CP10K)-normalized. chemCPA/biolord's
    Gaussian/continuous-input mode (``GaussianNLLLoss``/MSE reconstruction,
    never NB/count-based here) and
    PerturbNet's own tutorial both expect CP10K (``target_sum=1e4``) + log1p,
    matching this project's logcp10k default -- call with
    ``target_sum=1e4`` for all three of chemCPA/biolord/ARC-STATE (ARC/STATE's
    own state/_cli/_tx/_preprocess_train.py calls a bare
    ``sc.pp.normalize_total(adata)`` -- median library size, no
    target_sum -- with no stated rationale, so it is not special-cased away
    from CP10K). A Gaussian/MSE loss does not crash on heavy-tailed raw
    counts, so skipping this step fails silently.

    Idempotent: if ``adata.layers["counts"]`` is already present, this is a
    no-op, since that means the input was already normalized (e.g. a
    precomputed logcp10k cache built by this function once and reused across
    several training runs; concurrent full-matrix
    ``sc.pp.normalize_total`` calls on the ~1.1M-cell x 21,145-gene raw
    matrix can run out of memory)."""
    import scanpy as sc

    if "counts" in adata.layers:
        return adata
    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=target_sum)
    sc.pp.log1p(adata)
    # sc.pp.log1p writes adata.uns["log1p"] = {"base": None} as provenance --
    # harmless in memory, but a newer anndata's h5ad serialization of that
    # None value isn't readable by the older anndata pinned in biolord
    # (IORegistryError: no read method for IOSpec(encoding_type='null', ...)
    # at /uns/log1p/base), which only surfaces once this normalized result is
    # cached to disk and re-loaded in a different env. Drop it -- no
    # downstream code depends on it.
    adata.uns.pop("log1p", None)
    return adata


def attach_metadata(adata: ad.AnnData, metadata: pd.DataFrame, args: argparse.Namespace) -> ad.AnnData:
    adata.obs = derive_missing_obs_columns(adata.obs, args)
    if args.condition_col not in adata.obs:
        raise ValueError(f"Missing required obs column {args.condition_col!r}")
    for col in [args.batch_col, args.cell_type_col]:
        if col not in adata.obs:
            raise ValueError(f"Missing required obs column {col!r}")

    meta_by_condition = metadata.set_index(args.metadata_condition_col)
    condition = adata.obs[args.condition_col].astype(str)
    keep = condition.isin(meta_by_condition.index).to_numpy()
    adata = adata[keep].copy()
    condition = adata.obs[args.condition_col].astype(str)
    for col in [
        args.panel_role_col,
        args.drug_a_col,
        args.drug_b_col,
        args.category_a_col,
        args.category_b_col,
    ]:
        adata.obs[col] = condition.map(meta_by_condition[col]).fillna("").astype(str).to_numpy()
    adata.obs[args.condition_col] = condition.astype(str).to_numpy()
    adata.obs[args.batch_col] = adata.obs[args.batch_col].astype(str).to_numpy()
    adata.obs[args.cell_type_col] = adata.obs[args.cell_type_col].astype(str).to_numpy()
    return adata


def assign_new_drug_splits(
    adata: ad.AnnData,
    metadata: pd.DataFrame,
    heldout_drugs: set[str],
    args: argparse.Namespace,
) -> set[str]:
    present_conditions = set(adata.obs[args.condition_col].astype(str).unique())
    ood_conditions: set[str] = set()
    for _, row in metadata.iterrows():
        condition_id = str(row[args.metadata_condition_col])
        if condition_id not in present_conditions:
            continue
        role = str(row[args.panel_role_col])
        if role == "single" and str(row[args.drug_a_col]) in heldout_drugs:
            ood_conditions.add(condition_id)
        elif role == "pair" and (
            str(row[args.drug_a_col]) in heldout_drugs or str(row[args.drug_b_col]) in heldout_drugs
        ):
            ood_conditions.add(condition_id)

    rng = np.random.default_rng(args.seed)
    split = np.full(adata.n_obs, "train", dtype=object)
    condition = adata.obs[args.condition_col].astype(str)
    ood_mask = condition.isin(ood_conditions).to_numpy()
    split[ood_mask] = "ood"
    trainable = np.where(~ood_mask)[0]
    n_valid = int(round(args.validation_fraction * len(trainable)))
    if n_valid > 0:
        valid_idx = rng.choice(trainable, size=n_valid, replace=False)
        split[valid_idx] = "valid"
    adata.obs["chemcpa_split"] = pd.Categorical(split, categories=["train", "valid", "ood"])
    return ood_conditions


def observed_and_predicted_response(
    model,
    adata: ad.AnnData,
    condition_id: str,
    drugs_row: np.ndarray,
    control_indices: np.ndarray,
    cov_all: list[np.ndarray],
    args: argparse.Namespace,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    target_indices = np.where(adata.obs[args.condition_col].astype(str).to_numpy() == condition_id)[0]
    if len(target_indices) == 0:
        raise ValueError(f"No cells available for condition {condition_id!r}")
    ctrl_indices = matched_control_indices(adata.obs, target_indices, control_indices, args.batch_col, args.cell_type_col, rng)
    target = dense(adata.X[target_indices]).astype(np.float32)
    control = dense(adata.X[ctrl_indices]).astype(np.float32)
    drugs = np.repeat(drugs_row[None, :], len(ctrl_indices), axis=0).astype(np.float32)
    covariates = [cov[ctrl_indices].astype(np.float32) for cov in cov_all]
    model.eval()
    with torch.no_grad():
        recon, _ = model.predict(
            genes=torch.as_tensor(control, dtype=torch.float32, device=device),
            drugs=torch.as_tensor(drugs, dtype=torch.float32, device=device),
            covariates=[torch.as_tensor(c, dtype=torch.float32, device=device) for c in covariates],
        )
        dim = recon.shape[1] // 2
        predicted = recon[:, :dim].cpu().numpy()
    return target.mean(axis=0) - control.mean(axis=0), predicted.mean(axis=0) - control.mean(axis=0)


def condition_drug_vector(row: pd.Series, args: argparse.Namespace, drug_to_idx: dict[str, int]) -> np.ndarray:
    out = np.zeros(len(drug_to_idx), dtype=np.float32)
    role = str(row[args.panel_role_col])
    if role == "single":
        out[drug_to_idx[str(row[args.drug_a_col])]] = 1.0
    elif role == "pair":
        out[drug_to_idx[str(row[args.drug_a_col])]] = 1.0
        out[drug_to_idx[str(row[args.drug_b_col])]] = 1.0
    return out


def train_model(
    adata: ad.AnnData,
    drug_all: np.ndarray,
    cov_all: list[np.ndarray],
    cov_maps: dict[str, dict[str, int]],
    drug_embedding: torch.nn.Embedding,
    args: argparse.Namespace,
    device: torch.device,
):
    sys.path.insert(0, str(Path("external/chemCPA-main").resolve()))
    from chemCPA.model import ComPert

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
    doser_type = None if args.doser_type == "none" else args.doser_type
    model = ComPert(
        num_genes=adata.n_vars,
        num_drugs=drug_all.shape[1],
        num_covariates=[len(cov_maps[args.cell_type_col]), len(cov_maps[args.batch_col])],
        device=str(device),
        seed=args.seed,
        patience=args.patience,
        doser_type=doser_type,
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
                _, _, (latent_basal, _, _) = model.predict(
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
    return model, pd.DataFrame(history), float(best_valid), train_idx, valid_idx


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    rng = np.random.default_rng(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    fingerprints = read_fingerprints(args.fingerprints)
    metadata = read_metadata(args, fingerprints)
    heldout_drugs = select_heldout_drugs(metadata, args)
    heldout_set = set(heldout_drugs)

    adata = ad.read_h5ad(args.input)
    adata.obs_names_make_unique()
    normalize_raw_counts(adata, target_sum=1e4)
    adata = attach_metadata(adata, metadata, args)
    if args.cells_per_condition > 0:
        keep = choose_condition_cells(adata.obs, args.condition_col, args.cells_per_condition, args.seed)
        adata = adata[keep].copy()

    ood_conditions = assign_new_drug_splits(adata, metadata, heldout_set, args)
    response_scale = standardize_train_features(adata, out, "chemcpa_split")

    drug_names = sorted(
        set(metadata.loc[metadata[args.panel_role_col] == "single", args.drug_a_col].astype(str))
        | set(metadata.loc[metadata[args.panel_role_col] == "pair", args.drug_a_col].astype(str))
        | set(metadata.loc[metadata[args.panel_role_col] == "pair", args.drug_b_col].astype(str))
    )
    drug_names = [drug for drug in drug_names if drug in fingerprints.index]
    drug_to_idx = {drug: i for i, drug in enumerate(drug_names)}
    fingerprints_used = fingerprints.loc[drug_names].to_numpy(dtype=np.float32)
    drug_embedding = torch.nn.Embedding.from_pretrained(torch.as_tensor(fingerprints_used, dtype=torch.float32), freeze=True)
    pd.DataFrame(fingerprints_used, index=drug_names).to_csv(out / "drug_morgan_fingerprints.csv")
    pd.DataFrame({"drug": drug_names}).to_csv(out / "drug_metadata.csv", index=False)
    pd.DataFrame({"heldout_drug": heldout_drugs}).to_csv(out / "heldout_drugs.csv", index=False)

    cov_maps = {
        args.cell_type_col: {x: i for i, x in enumerate(sorted(adata.obs[args.cell_type_col].astype(str).unique()))},
        args.batch_col: {x: i for i, x in enumerate(sorted(adata.obs[args.batch_col].astype(str).unique()))},
    }
    (out / "covariate_maps.json").write_text(json.dumps(cov_maps, indent=2) + "\n")

    drug_all = drug_matrix(adata.obs, args, drug_to_idx)
    cov_all = covariate_matrices(adata.obs, args, cov_maps)
    model, history, best_valid, train_idx, valid_idx = train_model(
        adata, drug_all, cov_all, cov_maps, drug_embedding, args, device
    )
    history.to_csv(out / "training_history.csv", index=False)

    meta_by_condition = metadata.set_index(args.metadata_condition_col)
    present_conditions = set(adata.obs[args.condition_col].astype(str).unique())
    control_indices = np.where(adata.obs[args.panel_role_col].astype(str).to_numpy() == "control")[0]
    program_names = list(map(str, adata.var_names))

    condition_ids: list[str] = []
    observed_rows: list[np.ndarray] = []
    predicted_rows: list[np.ndarray] = []
    metadata_rows: list[dict[str, object]] = []

    single_meta = metadata.loc[
        (metadata[args.panel_role_col] == "single")
        & metadata[args.drug_a_col].isin(heldout_set)
        & metadata[args.metadata_condition_col].isin(present_conditions)
    ].copy()
    for drug, group in single_meta.groupby(args.drug_a_col, observed=False):
        observed_group = []
        predicted_group = []
        source_ids = []
        for _, row in group.sort_values(args.metadata_condition_col).iterrows():
            source_condition = str(row[args.metadata_condition_col])
            drugs_row = condition_drug_vector(row, args, drug_to_idx)
            observed, predicted = observed_and_predicted_response(
                model, adata, source_condition, drugs_row, control_indices, cov_all, args, rng, device
            )
            observed_group.append(observed * response_scale)
            predicted_group.append(predicted * response_scale)
            source_ids.append(source_condition)
        if not observed_group:
            continue
        condition_id = f"holdout:{drug}__single"
        condition_ids.append(condition_id)
        observed_rows.append(np.vstack(observed_group).mean(axis=0))
        predicted_rows.append(np.vstack(predicted_group).mean(axis=0))
        metadata_rows.append(
            {
                "condition_id": condition_id,
                "source_condition_id": ";".join(source_ids),
                "prediction_role": "single",
                "heldout_drug": str(drug),
                "known_partner": "",
                "drug_a": str(drug),
                "drug_b": "",
                "category_a": str(group[args.category_a_col].iloc[0]),
                "category_b": "",
                "category_pair": "",
                "combo_key": str(drug),
                "n_source_conditions": int(len(source_ids)),
                "n_heldout_components": 1,
            }
        )

    pair_meta = metadata.loc[
        (metadata[args.panel_role_col] == "pair")
        & metadata[args.metadata_condition_col].isin(present_conditions)
        & (metadata[args.drug_a_col].isin(heldout_set) | metadata[args.drug_b_col].isin(heldout_set))
    ].copy()
    for _, row in pair_meta.sort_values(args.metadata_condition_col).iterrows():
        source_condition = str(row[args.metadata_condition_col])
        drug_a = str(row[args.drug_a_col])
        drug_b = str(row[args.drug_b_col])
        held_components = [drug for drug in [drug_a, drug_b] if drug in heldout_set]
        if not held_components:
            continue
        drugs_row = condition_drug_vector(row, args, drug_to_idx)
        observed, predicted = observed_and_predicted_response(
            model, adata, source_condition, drugs_row, control_indices, cov_all, args, rng, device
        )
        observed = observed * response_scale
        predicted = predicted * response_scale
        for heldout_drug in held_components:
            known_partner = drug_b if heldout_drug == drug_a else drug_a
            condition_id = f"holdout:{heldout_drug}__pair:{source_condition}"
            condition_ids.append(condition_id)
            observed_rows.append(observed)
            predicted_rows.append(predicted)
            metadata_rows.append(
                {
                    "condition_id": condition_id,
                    "source_condition_id": source_condition,
                    "prediction_role": "pair",
                    "heldout_drug": heldout_drug,
                    "known_partner": known_partner if known_partner not in heldout_set else "",
                    "drug_a": drug_a,
                    "drug_b": drug_b,
                    "category_a": str(row[args.category_a_col]),
                    "category_b": str(row[args.category_b_col]),
                    "category_pair": "|".join(sorted([str(row[args.category_a_col]), str(row[args.category_b_col])])),
                    "combo_key": "|".join(sorted([drug_a, drug_b])),
                    "n_source_conditions": 1,
                    "n_heldout_components": int(len(held_components)),
                }
            )

    if not condition_ids:
        raise ValueError("No held-out conditions could be scored")

    observed = np.vstack(observed_rows)
    predicted = np.vstack(predicted_rows)
    prediction_metadata = pd.DataFrame(metadata_rows)
    pd.DataFrame(observed, index=condition_ids, columns=program_names).to_csv(out / "observed_response.csv")
    pd.DataFrame(predicted, index=condition_ids, columns=program_names).to_csv(out / "predicted_response.csv")
    pd.DataFrame(observed - predicted, index=condition_ids, columns=program_names).to_csv(
        out / "prediction_residual_response.csv"
    )
    prediction_metadata.to_csv(out / "prediction_conditions.csv", index=False)

    metrics = metrics_frame(condition_ids, observed, predicted, prediction_metadata)
    metrics.to_csv(out / "prediction_metrics_by_condition.csv", index=False)
    top_residual_programs(condition_ids, program_names, observed, predicted, args.top_n).to_csv(
        out / "top_prediction_residual_programs.csv", index=False
    )

    summary_rows = scenario_summary_rows(
        "chemCPA RDKit ComPert new-drug holdout", metrics, observed, predicted, role_groups(metrics))
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "prediction_metrics_summary.csv", index=False)

    run_summary = {
        "method": "chemCPA RDKit ComPert new-drug holdout",
        "input": args.input,
        "metadata": args.metadata,
        "fingerprints": args.fingerprints,
        "output_dir": str(out),
        "n_cells": int(adata.n_obs),
        "n_programs": int(adata.n_vars),
        "n_drugs_in_model": int(len(drug_names)),
        "n_heldout_drugs": int(len(heldout_drugs)),
        "heldout_drugs": heldout_drugs,
        "n_ood_conditions": int(len(ood_conditions)),
        "n_train_cells": int(len(train_idx)),
        "n_validation_cells": int(len(valid_idx)),
        "n_ood_cells": int((adata.obs["chemcpa_split"].astype(str) == "ood").sum()),
        "cells_per_condition": int(args.cells_per_condition),
        "max_epochs": int(args.max_epochs),
        "epochs_run": int(len(history)),
        "elapsed_seconds": round(time.time() - started, 1),
        "batch_size": int(args.batch_size),
        "n_latent": int(args.n_latent),
        "doser_type": args.doser_type,
        "best_validation_reconstruction_loss": float(best_valid),
        "summary": summary_rows,
    }
    (out / "summary.json").write_text(json.dumps(clean_json(run_summary), indent=2) + "\n")
    print(json.dumps(clean_json(run_summary), indent=2))


if __name__ == "__main__":
    main()
