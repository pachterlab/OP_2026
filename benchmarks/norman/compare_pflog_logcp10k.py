#!/usr/bin/env python3
"""PING on the K562 CRISPRa (Norman) PFlog basis vs the logcp10k basis (Supplemental Table tab:norman_pflog_vs_logcp10k).

Scores the PFlog PING runs exactly as the main tables score the logcp10k ones: runs
``stratify_unseen_gene_combo_seen.py`` with the Norman configuration's PING directory swapped for the PFlog runs (same
common condition sets; combo_seen2 = the pair model, the unseen-gene strata = go_two_stage_pair_model, EB target),
then pairs its PING rows with the logcp10k stratified CSV. Writes the PFlog stratified CSVs and the comparison table
to --output-dir.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stratify_unseen_gene_combo_seen as st  # noqa: E402

STRATA = [("combo_seen0", "both genes unseen"), ("combo_seen1", "one gene unseen"),
          ("combo_seen2", "both genes seen"), ("unseen_single", "unseen single gene")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pflog-ping-dir", default="norman_ping_programs_pflog_pairmodel/seed{seed}",
                        help="PFlog PING run directories under results/, with a {seed} placeholder.")
    parser.add_argument("--logcp10k-stratified", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pflog_csv = out / "norman_pflog_stratified.csv"

    cfg = dict(st.DATASETS["norman"])
    cfg.update(ping_dir=args.pflog_ping_dir, out_csv=str(pflog_csv),
               gears_style_out_csv=str(out / "norman_pflog_gears_style_stratified.csv"))
    st.DATASETS["norman_pflog"] = cfg
    sys.argv = ["stratify", "--dataset", "norman_pflog"]
    st.main()

    rows = []
    for tag, path in (("logcp10k", args.logcp10k_stratified), ("pflog", pflog_csv)):
        df = pd.read_csv(path)
        df = df[(df["model"] == "ping") & df["group"].isin([g for g, _ in STRATA])]
        agg = df.groupby("group").agg(n=("n_conditions", "mean"), cosine=("mean_cosine", "mean"), rrmse=("rrmse", "mean"),
                                      seeds=("seed", "nunique"), n_by_seed=("n_conditions", lambda x: tuple(x)))
        agg.columns = [f"{tag}_{c}" for c in agg.columns]
        rows.append(agg)
    table = pd.concat(rows, axis=1).loc[[g for g, _ in STRATA]]
    table.index = [f"{g} ({d})" for g, d in STRATA]
    table.to_csv(out / "norman_pflog_vs_logcp10k.csv")
    print(table.round(3).to_string())
    print("identical per-seed N in both normalizations:", (table["logcp10k_n_by_seed"] == table["pflog_n_by_seed"]).all())


if __name__ == "__main__":
    main()
