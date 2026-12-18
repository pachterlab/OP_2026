#!/usr/bin/env python3
"""Train and score SAMS-VAE (Bereket & Karaletsos, NeurIPS 2023) on Norman,
on the canonical combo_seen2 stratum (both perturbed genes' singles already
seen in training, only the specific pairing withheld).

Split provenance -- read before changing --seed:
SAMS-VAE's own NormanOODCombinationDataModule._get_split_labels holds out
entire combo IDENTITIES via frac_combinations_train/test, with ALL single-
guide cells unconditionally in train/val -- it has no combo_seen0/1/2
concept and no mechanism at all for withholding a gene's own single-KO
profile. This puts it in the SAME fairness category as CIPHER/scGen in
stratify_unseen_gene_combo_seen.py (unconditional single-KO access): it can
only be fairly compared against PING/GEARS on the combo_seen2 stratum, not
combo_seen0/combo_seen1/unseen_single, where the other methods' genuine
held-out-gene information deficit would make the comparison meaningless.
This script therefore builds its OWN data module subclass
(PINGCanonicalSplitNormanDataModule, defined inline below) whose
_get_split_labels assigns exactly the canonical combo_seen2 pairs (read from
--split-subgroup-pkl) to "test" and everything else (every single + every
other combo pairing) to train/val -- NOT SAMS-VAE's own randomized
frac_combinations_train/test split.

Two numerical safeguards for SAMS-VAE's own code:
  1. basal_encoder_input_normalization="log_standardize" has no epsilon --
     a gene landing at exactly zero variance WITHIN the training split
     (not just the full dataset -- HVG selection on the full dataset alone
     isn't sufficient) causes NaN from the very first forward pass. This
     script monkeypatches a floor onto batch_log_std.
  2. The original paper's own gradient_clip_norm=100 (from
     paper/experiments/norman_ood/configs/sweep_sams_vae_correlated_hvg.yaml)
     is essential for stability -- omitting it lets the loss explode
     (~1e+32 within one epoch) even with safeguard 1.

Gene panel: reads data/samsvae_norman_gears/norman.h5ad (built by
prepare_samsvae_norman_data.py), an HVG-restricted panel (~2000 genes +
PING's own design genes force-kept) -- NOT the full geo_norman_gears panel
every other Norman baseline uses. This is a genuine numerical necessity for
this architecture on a full transcriptome (see that script's own docstring),
not a shortcut -- SAMS-VAE's own response/metrics are therefore reported in
its own restricted gene space, following the same "score a baseline in its
own space when it structurally can't share the full panel" precedent as
CIPHER's Sigma-space and scFoundation-GEARS's own dataset in this project.
Cross-method cosine/RRMSE comparison against full-panel methods is still
valid (both are computed against ground truth in the SAME method's own
space), but do not expect SAMS-VAE's per-gene residual breakdowns to align
positionally with another method's full-panel ones.

Usage:
  conda activate samsvae
  python benchmarks/norman/run_samsvae_norman_ping.py \\
      --samsvae-repo external/sams-vae \\
      --split-conditions-csv results/norman_gears_local_geo/seed1/gears_split_conditions.csv \\
      --split-subgroup-pkl results/norman_gears_local_geo/seed1/gears_split_subgroup.pkl \\
      --seed 1 --output-dir results/norman_samsvae_geo/seed1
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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--samsvae-repo", required=True, help="Path to a cloned insitro/sams-vae checkout.")
    p.add_argument("--adata", default="data/samsvae_norman_gears/norman.h5ad")
    p.add_argument(
        "--design-csv", required=True,
        help="Same design matrix prepare_samsvae_norman_data.py used -- gives the exact "
             "guide_<GENE> column order the model's own D tensor expects.",
    )
    p.add_argument(
        "--split-conditions-csv", required=True,
        help="Canonical GEARS split (for provenance/logging only -- the actual test-set membership "
             "comes from --split-subgroup-pkl's combo_seen2 list).",
    )
    p.add_argument(
        "--split-subgroup-pkl", required=True,
        help="Canonical GEARS subgroup pickle -- test_subgroup['combo_seen2'] defines the exact "
             "held-out conditions this script scores.",
    )
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--max-epochs", type=int, default=200)
    p.add_argument("--gradient-clip-norm", type=float, default=100.0)
    p.add_argument("--guide", default="SAMSVAECorrelatedNormalGuide",
                   help="The guide of the SAMS-VAE paper's primary Norman configuration "
                        "(sweep_sams_vae_correlated_hvg.yaml in the sams-vae repository), "
                        "rather than the cheaper mean-field guide.")
    p.add_argument("--n-latent", type=int, default=100)
    p.add_argument("--decoder-n-hidden", type=int, default=350)
    p.add_argument("--encoder-n-hidden", type=int, default=350)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--n-particles", type=int, default=5, help="Training-time particle count (ELBO estimate).")
    p.add_argument("--ate-n-particles", type=int, default=2500,
                   help="Posterior-sampling particles for the final ATE prediction (matches the "
                        "paper's own eval sweep: paper/experiments/norman_ood/2_launch_sweep_evals.py).")
    p.add_argument("--device", default="cpu")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--metrics-python", default=sys.executable,
                   help="Interpreter for the final ping.predict metrics step -- samsvae lacks "
                        "the 'ping' package, so pass e.g. ~/miniconda3/envs/ping/bin/python explicitly.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(Path(args.samsvae_repo).resolve()))
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    import anndata
    import sams_vae.data as sams_data
    import sams_vae.data.norman.data_module as norman_dm
    from sams_vae.data.norman.data_module import BaseNormanDataModule
    from sams_vae.models.utils.perturbation_lightning_module import TrainConfigPerturbationLightningModule
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint

    # --- Safeguard 1: epsilon floor on batch_log_std (see module docstring) ---
    _orig_batch_log_std = norman_dm.batch_log_std

    def _patched_batch_log_std(X, log_mean, correction=1, step_size=1000):
        return torch.clamp(_orig_batch_log_std(X, log_mean, correction, step_size), min=1e-3)

    norman_dm.batch_log_std = _patched_batch_log_std

    # --- Canonical combo_seen2 test set ---
    # numpy 1.x/2.x pickle-format compat: gears_split_subgroup.pkl was written
    # under a numpy>=2.0 env (which renamed its internal numpy.core module to
    # numpy._core); samsvae's exact-pinned numpy==1.24.3 has no such
    # module, so a bare pickle.load fails with ModuleNotFoundError. Aliasing
    # numpy._core -> numpy.core (the standard shim for this incompatibility)
    # resolves it without re-pickling the canonical split file.
    import numpy.core as _npcore
    sys.modules.setdefault("numpy._core", _npcore)
    sys.modules.setdefault("numpy._core.multiarray", _npcore.multiarray)
    sys.modules.setdefault("numpy._core.numeric", _npcore.numeric)
    with open(args.split_subgroup_pkl, "rb") as handle:
        subgroup = pickle.load(handle)
    combo_seen2_conditions = sorted(set(map(str, subgroup.get("test_subgroup", {}).get("combo_seen2", []))))
    print(f"Canonical combo_seen2 test conditions ({len(combo_seen2_conditions)}): {combo_seen2_conditions[:5]}...")
    if not combo_seen2_conditions:
        raise ValueError(f"No combo_seen2 conditions found in {args.split_subgroup_pkl}")

    # --- Custom data module: inject the canonical split instead of SAMS-VAE's own random one ---
    class PINGCanonicalSplitNormanDataModule(BaseNormanDataModule):
        def __init__(
            self, canonical_test_conditions, val_fraction=0.1, split_seed=0,
            encode_combos_as_unique=False, batch_size=128, highly_variable_genes_only=False,
            data_path=None,
        ):
            split_kwargs = dict(
                canonical_test_conditions=tuple(canonical_test_conditions),
                val_fraction=val_fraction, split_seed=split_seed,
            )
            super().__init__(
                split_kwargs=split_kwargs, encode_combos_as_unique=encode_combos_as_unique,
                batch_size=batch_size, highly_variable_genes_only=highly_variable_genes_only,
                data_path=data_path,
            )

        @staticmethod
        def _get_split_labels(obs, canonical_test_conditions, val_fraction=0.1, split_seed=0):
            test_set = set(canonical_test_conditions)
            test_mask = obs["guide_identity"].astype(str).isin(test_set).to_numpy()
            rng = np.random.default_rng(split_seed)
            rest_idx = np.where(~test_mask)[0]
            rng.shuffle(rest_idx)
            n_val = int(round(val_fraction * len(rest_idx)))
            val_positions = set(rest_idx[:n_val].tolist())
            labels = np.full(len(obs), "train", dtype=object)
            labels[test_mask] = "test"
            for pos in val_positions:
                if not test_mask[pos]:
                    labels[pos] = "val"
            return pd.Series(labels, index=obs.index)

    sams_data.PINGCanonicalSplitNormanDataModule = PINGCanonicalSplitNormanDataModule

    print(f"Loading {args.adata} ...")
    data_module = PINGCanonicalSplitNormanDataModule(
        canonical_test_conditions=combo_seen2_conditions,
        val_fraction=args.val_fraction,
        split_seed=args.seed,
        batch_size=args.batch_size,
        highly_variable_genes_only=False,  # already HVG-restricted by prepare_samsvae_norman_data.py
        data_path=args.adata,
    )
    n_test_found = len(data_module.test_dataset)
    print(f"  train={len(data_module.train_dataset)} val={len(data_module.val_dataset)} test={n_test_found} cells")
    if n_test_found == 0:
        raise ValueError(
            "Zero test cells found -- combo_seen2 conditions from --split-subgroup-pkl did not match "
            "any adata.obs['guide_identity'] value (check that --adata was built by "
            "prepare_samsvae_norman_data.py against the SAME geo_norman_gears population)."
        )

    config = {
        "name": f"norman_samsvae_ping_seed{args.seed}",
        "seed": args.seed,
        "max_epochs": args.max_epochs,
        "gradient_clip_norm": args.gradient_clip_norm,
        "model": "SAMSVAEModel",
        "model_kwargs": {
            "mask_prior_prob": 0.01,
            "embedding_prior_scale": 1,
            "likelihood_key": "library_nb",
            "decoder_n_layers": 1,
            "decoder_n_hidden": args.decoder_n_hidden,
            "n_latent": args.n_latent,
        },
        "guide": args.guide,
        "guide_kwargs": {
            "n_latent": args.n_latent,
            "basal_encoder_n_layers": 1,
            "basal_encoder_n_hidden": args.encoder_n_hidden,
            "basal_encoder_input_normalization": "log_standardize",
            "embedding_encoder_n_layers": 4,
            "embedding_encoder_n_hidden": args.encoder_n_hidden,
            "mean_field_encoder": True,
        },
        "loss_module": "SAMSVAE_ELBOLossModule",
        "lightning_module_kwargs": {"lr": args.lr, "n_particles": args.n_particles},
        "predictor": "SAMSVAEPredictor",
    }
    config["model_kwargs"]["n_treatments"] = data_module.get_d_var_info().shape[0]
    config["model_kwargs"]["n_phenos"] = data_module.get_x_var_info().shape[0]
    config["guide_kwargs"]["n_treatments"] = data_module.get_d_var_info().shape[0]
    config["guide_kwargs"]["n_phenos"] = data_module.get_x_var_info().shape[0]
    config["guide_kwargs"]["x_normalization_stats"] = data_module.get_x_train_statistics()

    pl.seed_everything(args.seed)
    lightning_module = TrainConfigPerturbationLightningModule(
        config=config,
        D_obs_counts_train=data_module.get_train_perturbation_obs_counts(),
        D_obs_counts_val=data_module.get_val_perturbation_obs_counts(),
        D_obs_counts_test=data_module.get_test_perturbation_obs_counts(),
    )

    checkpoint_dir = out / "checkpoints"
    checkpoint_callback = ModelCheckpoint(
        dirpath=str(checkpoint_dir), save_top_k=1, monitor="val/loss", mode="min",
        auto_insert_metric_name=False, filename="best",
    )
    accelerator = "gpu" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu"
    trainer = pl.Trainer(
        accelerator=accelerator, callbacks=[checkpoint_callback],
        max_epochs=args.max_epochs, gradient_clip_val=args.gradient_clip_norm,
        default_root_dir=str(out),
    )
    t_train = time.time()
    trainer.fit(lightning_module, train_dataloaders=data_module.train_dataloader(),
                val_dataloaders=data_module.val_dataloader())
    train_seconds = time.time() - t_train

    best_path = checkpoint_callback.best_model_path
    print(f"Best checkpoint: {best_path}")
    # Force the checkpoint (whichever device it trained on -- GPU when
    # --device cuda) back onto CPU before ATE estimation: dosages_alt/
    # dosages_control/condition_values below are plain CPU tensors, and
    # estimate_average_treatment_effects does not itself move them, so a
    # GPU-resident model+guide would otherwise fail on a device mismatch.
    # Training is the part that benefits from GPU speed; the one-time ATE
    # pass afterward does not need it.
    lightning_module = TrainConfigPerturbationLightningModule.load_from_checkpoint(
        best_path, map_location="cpu")
    lightning_module = lightning_module.cpu()
    predictor = lightning_module.predictor

    # --- Build dosages_alt (combo_seen2 pairs) / dosages_control (all-zero) ---
    design = pd.read_csv(args.design_csv, index_col=0)
    guide_cols = list(data_module.d_var_info.index)  # exact column order the model's D expects, e.g. "guide_AHR"
    design_genes = [c.removeprefix("guide_") for c in guide_cols]  # design.columns are bare gene names, e.g. "AHR"
    missing_design_cols = [g for g in design_genes if g not in design.columns]
    if missing_design_cols:
        raise ValueError(f"Design matrix missing expected columns: {missing_design_cols[:5]}")

    scored_conditions = [c for c in combo_seen2_conditions if c in design.index]
    skipped = sorted(set(combo_seen2_conditions) - set(scored_conditions))
    if skipped:
        print(f"  {len(skipped)} combo_seen2 conditions absent from the design matrix, skipping: {skipped}")
    dosages_alt = torch.as_tensor(design.loc[scored_conditions, design_genes].to_numpy(dtype=np.float32))
    dosages_control = torch.zeros((1, len(design_genes)), dtype=torch.float32)

    print(f"Estimating average treatment effects for {len(scored_conditions)} combo_seen2 conditions "
          f"({args.ate_n_particles} particles) ...")
    gene_names = list(data_module.get_x_var_info().index)
    # model_kwargs.likelihood_key="library_nb" needs a library_size condition
    # value to decode, which a real training batch supplies per-cell but ATE
    # estimation (no real batch) does not -- matches this project's own
    # eval.py convention exactly (10,000, a representative library size, the
    # same reference scale as CP10K normalization) rather than a value this
    # script invented.
    condition_values = {"library_size": 10000 * torch.ones((1,))}
    pred_adata = predictor.estimate_average_treatment_effects(
        dosages_alt=dosages_alt, dosages_control=dosages_control, method="mean",
        n_particles=args.ate_n_particles, condition_values=condition_values,
        perturbation_names_alt=scored_conditions, x_var_info=pd.DataFrame(index=gene_names),
    )
    predicted = np.asarray(pred_adata.X, dtype=np.float64)

    # --- Real (observed) average treatment effects, same restricted gene panel ---
    # Scale-match the model's own training/generation space: SAMS-VAE's
    # BaseNormanDataModule.__init__ trains on RAW COUNTS (self.adata.X =
    # self.adata.layers["counts"]) and the library_nb likelihood generates
    # at raw-count scale (library_size=10000 fixed above) -- but
    # prepare_samsvae_norman_data.py deliberately left adata.X as
    # geo_norman_gears's own log-normalized representation (only ensuring
    # layers['counts'] exists), so reading args.adata directly here would
    # compute the "observed" side on log-normalized values while "predicted"
    # is raw-count-scale (a scale mismatch that gives RRMSE in the hundreds).
    # So the observed side uses raw counts too.
    full_adata = anndata.read_h5ad(args.adata)
    full_adata.X = full_adata.layers["counts"]
    from sams_vae.analysis.average_treatment_effects import estimate_data_average_treatment_effects
    ate_obs_adata = estimate_data_average_treatment_effects(
        full_adata, label_col="guide_identity", control_label="ctrl", method="mean",
    )
    observed = np.full((len(scored_conditions), len(gene_names)), np.nan, dtype=np.float64)
    obs_index = {str(c): i for i, c in enumerate(ate_obs_adata.obs_names)}
    for row, cond in enumerate(scored_conditions):
        if cond in obs_index:
            observed[row] = np.asarray(ate_obs_adata.X[obs_index[cond]], dtype=np.float64)
        else:
            print(f"  WARNING: no observed ATE found for {cond!r}, leaving NaN")

    pd.DataFrame(observed, index=scored_conditions, columns=gene_names).to_csv(out / "observed_response.csv")
    pd.DataFrame(predicted, index=scored_conditions, columns=gene_names).to_csv(out / "predicted_response.csv")

    elapsed = time.time() - started
    summary = {
        "method": "SAMS-VAE (Bereket & Karaletsos 2023)",
        "adata": args.adata,
        "gene_panel_note": "HVG-restricted (~2000 genes + PING design genes), NOT the full geo_norman_gears panel",
        "split": "canonical combo_seen2 (both genes' singles seen, injected -- not SAMS-VAE's own random OOD split)",
        "split_conditions_csv": args.split_conditions_csv,
        "split_subgroup_pkl": args.split_subgroup_pkl,
        "n_combo_seen2_conditions": len(combo_seen2_conditions),
        "n_scored_conditions": len(scored_conditions),
        "n_skipped_conditions": len(skipped),
        "guide": args.guide,
        "seed": args.seed,
        "max_epochs_requested": args.max_epochs,
        "best_checkpoint": best_path,
        "ate_n_particles": args.ate_n_particles,
        "elapsed_seconds": round(elapsed, 1),
        "train_seconds": round(train_seconds, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))

    # observed_response.csv/predicted_response.csv are already control-relative
    # deltas (from estimate_data/model_average_treatment_effects), NOT raw mean
    # expression -- evaluate_gears_ping_metrics.py would incorrectly subtract a
    # second ctrl-mean on top of that, so this uses score_response_csvs.py
    # instead (see its own docstring for why the two scripts aren't
    # interchangeable). Runs under --metrics-python since samsvae is
    # pinned to Python 3.9, incompatible with the 'ping' package's >=3.10
    # requirement.
    print("Scoring via score_response_csvs.py ...")
    import subprocess
    subprocess.run(
        [
            args.metrics_python,
            str(Path(__file__).with_name("score_response_csvs.py")),
            "--observed-response", str(out / "observed_response.csv"),
            "--predicted-response", str(out / "predicted_response.csv"),
            "--out-dir", str(out),
            "--model-label", "samsvae",
            "--target-label", "gene_space_hvg",
            "--seed", str(args.seed),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
