#!/usr/bin/env python3
"""Ground truth for the drug leave-one-combination-out rescoring, from the unified responses.

Writes ``<unified-dir>/<ds>_loco_canonical.csv``: the pair rows of ``<ds>_responses.csv``
(``benchmarks/helpers/build_unified_responses.py``), keyed by combo_key ("A|B", drugs sorted), with the ``.conditions.csv``
sidecar (condition_id, combo_key) that ``rescore_against_canonical.py --key-cols combo_key`` matches on.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--unified-dir", required=True)
    parser.add_argument("--datasets", required=True)
    args = parser.parse_args()
    u = Path(args.unified_dir)
    for ds in args.datasets.split(","):
        resp = pd.read_csv(u / f"{ds}_responses.csv", index_col=0)
        pairs = [k for k in resp.index if "|" in k]
        out = u / f"{ds}_loco_canonical.csv"
        resp.loc[pairs].to_csv(out)
        pd.DataFrame({"condition_id": pairs, "combo_key": pairs}).to_csv(f"{out}.conditions.csv", index=False)
        print(ds, len(pairs), "pairs ->", out)


if __name__ == "__main__":
    main()
