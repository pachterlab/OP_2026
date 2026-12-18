#!/usr/bin/env python3
"""Execute the paper notebooks (notebooks/0*.ipynb): every benchmark figure and the numbers the paper quotes.

The notebooks only read finished results. ``--results-root`` is a results tree produced by
``scripts/reproduce_results.py`` or the repository's own ``results/`` (see notebooks/README.md); figures are written to
``--figures-dir``. By default each notebook is executed and saved in place with its outputs; ``--output-dir``
writes the executed copies elsewhere and leaves the tracked notebooks untouched.

Usage:
  python scripts/run_paper_notebooks.py --results-root results --figures-dir figures
  python scripts/run_paper_notebooks.py --only 02_pbmc_dosage --output-dir /tmp/executed
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-root", default=str(ROOT / "results"))
    parser.add_argument("--figures-dir", default=str(ROOT / "figures"))
    parser.add_argument("--output-dir", default=None, help="Write executed notebooks here instead of in place.")
    parser.add_argument("--only", nargs="+", default=None, help="Notebook names (without .ipynb) to run.")
    parser.add_argument("--timeout", type=int, default=1800, help="Seconds allowed per cell.")
    args = parser.parse_args()

    os.environ["PING_RESULTS_ROOT"] = str(Path(args.results_root).resolve())
    os.environ["PING_FIGURES_DIR"] = str(Path(args.figures_dir).resolve())
    out_dir = Path(args.output_dir).resolve() if args.output_dir else NOTEBOOK_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(NOTEBOOK_DIR.glob("0*.ipynb"))
    if args.only:
        wanted = {name.removesuffix(".ipynb") for name in args.only}
        unknown = wanted - {p.stem for p in paths}
        if unknown:
            parser.error(f"unknown notebooks: {sorted(unknown)}")
        paths = [p for p in paths if p.stem in wanted]
    for path in paths:
        start = time.time()
        nb = nbformat.read(path, as_version=4)
        NotebookClient(nb, timeout=args.timeout, kernel_name="python3",
                       resources={"metadata": {"path": str(NOTEBOOK_DIR)}}).execute()
        nbformat.write(nb, out_dir / path.name)
        print(f"{path.name}: {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
