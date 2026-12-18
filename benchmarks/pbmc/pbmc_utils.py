"""Shared utilities for PBMC benchmark scripts."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from ping.metrics import clean_json  # re-exported for benchmark scripts

__all__ = [
    "clean_json",
    "dense",
    "choose_condition_cells",
    "standardize_train_features",
    "select_heldout_drugs",
]


def dense(x) -> np.ndarray:
    return x.toarray() if hasattr(x, "toarray") else np.asarray(x)


def choose_condition_cells(obs: pd.DataFrame, condition_col: str, cap: int, seed: int) -> np.ndarray:
    """Return sorted integer indices, capping each condition group at `cap` cells."""
    if cap <= 0:
        return np.arange(len(obs))
    rng = np.random.default_rng(seed)
    keep: list[np.ndarray] = []
    for _, indices in obs.groupby(condition_col, observed=False).indices.items():
        idx = np.asarray(indices, dtype=int)
        if len(idx) > cap:
            idx = rng.choice(idx, size=cap, replace=False)
        keep.append(idx)
    return np.sort(np.concatenate(keep)) if keep else np.array([], dtype=int)


def standardize_train_features(adata: ad.AnnData, out: Path, split_col: str) -> np.ndarray:
    """Z-score features using training-set statistics; write CSV and return scale."""
    train_mask = adata.obs[split_col].astype(str).to_numpy() == "train"
    if not np.any(train_mask):
        raise ValueError(f"Cannot standardize features: no train cells in {split_col!r}")
    train_x = dense(adata.X[train_mask]).astype(np.float32)
    center = train_x.mean(axis=0)
    scale = train_x.std(axis=0)
    scale[~np.isfinite(scale) | (scale <= 1e-8)] = 1.0
    x = dense(adata.X).astype(np.float32)
    adata.X = (x - center) / scale
    pd.DataFrame(
        {
            "program": [f"P{i:02d}" for i in range(1, adata.n_vars + 1)],
            "train_mean": center,
            "train_sd": scale,
        }
    ).to_csv(out / "feature_standardization.csv", index=False)
    return scale.astype(np.float32)


def select_heldout_drugs(metadata: pd.DataFrame, args: argparse.Namespace) -> list[str]:
    """Deterministic held-out drug set shared by the PING and chemCPA new-drug runners.

    Precedence: an explicit ``--heldout-drugs-file``, then a ``--heldout-drugs`` list,
    otherwise an auto split combining two seeded random draws: ``--n-heldout-pair-drugs``
    pair-panel drugs (giving both scenario B -- one held-out drug combined with a known
    partner -- and scenario C -- two held-out drugs combined -- real sample sizes)
    plus ``--n-heldout-drugs`` single-only drugs (scenario A). Held-out drugs must have
    single-drug rows in ``metadata``.

    Changing ``--n-heldout-pair-drugs`` from 0 changes the held-out set for every
    caller of this function (currently PING's and chemCPA's new-drug scripts, which
    both call it with the same seed/args so their held-out sets stay identical) --
    ARC/STATE's PBMC new-drug baseline reads this set from PING's ``heldout_drugs.csv``
    but is trained/scored separately, so widening the pool desyncs its already-computed
    results until it is rerun.
    """
    single_drugs = sorted(metadata.loc[metadata[args.panel_role_col] == "single", args.drug_a_col].astype(str).unique())
    pair_rows = metadata.loc[metadata[args.panel_role_col] == "pair", [args.drug_a_col, args.drug_b_col]]
    pair_drugs = sorted(set(pair_rows[args.drug_a_col].astype(str)) | set(pair_rows[args.drug_b_col].astype(str)))

    if getattr(args, "heldout_drugs_file", "").strip():
        df = pd.read_csv(args.heldout_drugs_file)
        if "heldout_drug" not in df.columns:
            raise ValueError("--heldout-drugs-file must have a 'heldout_drug' column")
        return sorted(df["heldout_drug"].astype(str).tolist())
    elif args.heldout_drugs.strip():
        heldout = [x.strip() for x in args.heldout_drugs.split(",") if x.strip()]
    else:
        heldout = []
        n_heldout_pair_drugs = int(getattr(args, "n_heldout_pair_drugs", 0))
        if n_heldout_pair_drugs == 0 and args.anchor_pair_drug.lower() != "none" and len(pair_rows) > 0:
            # Single-anchor path, for callers that pass --anchor-pair-drug
            # with --n-heldout-pair-drugs 0.
            if args.anchor_pair_drug.lower() == "auto":
                degree = Counter(pair_rows[args.drug_a_col].astype(str)) + Counter(pair_rows[args.drug_b_col].astype(str))
                heldout.append(sorted(degree.items(), key=lambda item: (-item[1], item[0]))[0][0])
            else:
                heldout.append(args.anchor_pair_drug)

        # Single-only draw first, so the single-only held-out drugs do not
        # depend on --n-heldout-pair-drugs -- the pair-panel draw below is
        # purely additive.
        rng = np.random.default_rng(args.seed)
        pool = [drug for drug in single_drugs if drug not in heldout and drug not in pair_drugs]
        n_extra = max(0, args.n_heldout_drugs - len(heldout))
        if n_extra > len(pool):
            raise ValueError(f"Requested {n_extra} extra held-out drugs, but only {len(pool)} non-pair drugs are available")
        if n_extra:
            heldout.extend(sorted(rng.choice(pool, size=n_extra, replace=False).tolist()))

        if n_heldout_pair_drugs > 0 and len(pair_drugs) > 0:
            pair_single_drugs = [d for d in pair_drugs if d in single_drugs]
            if n_heldout_pair_drugs > len(pair_single_drugs):
                raise ValueError(
                    f"Requested {n_heldout_pair_drugs} held-out pair-panel drugs, but only "
                    f"{len(pair_single_drugs)} pair-panel drugs have single-drug rows"
                )
            heldout.extend(sorted(rng.choice(pair_single_drugs, size=n_heldout_pair_drugs, replace=False).tolist()))

    missing = sorted(set(heldout) - set(single_drugs))
    if missing:
        raise ValueError(f"Held-out drugs do not have single-drug rows in metadata: {missing}")
    return sorted(dict.fromkeys(heldout))
