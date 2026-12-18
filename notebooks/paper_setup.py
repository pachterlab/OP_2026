"""Shared setup for the paper notebooks: where the results are, where figures go, and the two helper modules.

``RESULTS`` is the results root the notebooks read (the ``PING_RESULTS_ROOT`` environment variable, else
``results/`` in the repository); ``FIGURES`` is where figure PDFs are written (``PING_FIGURES_DIR``, else
``figures/``). ``pf`` is ``benchmarks/helpers/paper_figures.py`` and ``pt`` is ``benchmarks/helpers/paper_tables.py``.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "helpers"))

import paper_figures as pf  # noqa: E402
import paper_tables as pt  # noqa: E402

RESULTS = Path(os.environ.get("PING_RESULTS_ROOT", ROOT / "results")).resolve()
FIGURES = Path(os.environ.get("PING_FIGURES_DIR", ROOT / "figures")).resolve()

# One file every notebook's inputs include; its absence means the results are not in place.
_SENTINEL = RESULTS / "pbmc_ping_pair_model" / "prediction_metrics_summary.csv"
if not _SENTINEL.exists():
    raise FileNotFoundError(
        f"No paper results under {RESULTS}. The repository ships them in results/; set PING_RESULTS_ROOT "
        "only to point at another results tree produced by "
        "scripts/reproduce_results.py."
    )

pd.set_option("display.width", 220, "display.max_rows", 500, "display.max_colwidth", 70)


def _record_reads(log_path: str) -> None:
    """Append every file under RESULTS that this process opens for reading to ``log_path`` (used by
    scripts/make_results_bundle.py to list what the notebooks need)."""
    root = str(RESULTS) + os.sep

    def hook(event: str, args: tuple) -> None:
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        if isinstance(args[1], str) and any(c in args[1] for c in "wax+"):
            return
        real = os.path.realpath(os.fsdecode(args[0]))
        if real.startswith(root):
            with open(log_path, "a") as fh:
                fh.write(os.path.relpath(real, root) + "\n")

    sys.addaudithook(hook)


if os.environ.get("PING_RECORD_READS"):
    _record_reads(os.environ["PING_RECORD_READS"])

__all__ = ["ROOT", "RESULTS", "FIGURES", "pf", "pt"]
