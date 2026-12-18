#!/usr/bin/env python3
"""Convert run_gears_norman_ping.py's gears_split_subgroups.csv back into the
GEARS-native subgroup pickle format ({"test_subgroup": {...}, "val_subgroup": {...}})
expected by --split-subgroup-pkl, so a downstream run can lock the identical
split (including gears_subgroup stratification) without rerunning DataSplitter.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="gears_split_subgroups.csv from a run_gears_norman_ping.py run.")
    parser.add_argument("--output", required=True, help="Output subgroup pickle path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.input)
    subgroup: dict[str, dict[str, list[str]]] = {"test_subgroup": {}, "val_subgroup": {}}
    for (family, sub), group in df.groupby(["split_family", "subgroup"]):
        subgroup[f"{family}_subgroup"][sub] = group["condition"].tolist()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as handle:
        pickle.dump(subgroup, handle)
    print({key: {sub: len(conditions) for sub, conditions in value.items()} for key, value in subgroup.items()})


if __name__ == "__main__":
    main()
