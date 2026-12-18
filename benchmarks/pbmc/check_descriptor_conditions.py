#!/usr/bin/env python3
"""Guard before the PBMC descriptor leave-one-drug-out run: every sample_id in the descriptor metadata
(prepare_pbmc_full_new_drug_panel.py) must be a condition of the full-panel fit it is paired with. Exits non-zero
otherwise."""

from __future__ import annotations

import argparse
import sys

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-dir", required=True, help="ping.fit output with control_relative_response_eb.csv.")
    parser.add_argument("--metadata", required=True, help="full_panel_descriptor_metadata.csv.")
    args = parser.parse_args()
    fit = pd.read_csv(f"{args.fit_dir}/control_relative_response_eb.csv", index_col=0)
    meta = pd.read_csv(args.metadata)
    missing = sorted(set(meta["sample_id"].astype(str)) - set(fit.index.astype(str)))
    print(f"fit {fit.shape}, descriptor metadata {len(meta)} rows ({meta['panel_role'].value_counts().to_dict()}); "
          f"sample_ids missing from fit: {len(missing)} {missing[:5]}")
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
