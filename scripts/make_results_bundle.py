#!/usr/bin/env python3
"""Pack the result files the paper notebooks read into one archive.

Runs every notebook in ``notebooks/`` against ``--results-root`` while recording which files under it are opened,
then writes exactly those files to a ``.tar.gz`` (paths relative to the results root) with a manifest next to it.
Extracting the archive into an empty ``results/`` directory is enough to run every notebook.

Usage:
  python scripts/make_results_bundle.py --results-root results --output ping_paper_results.tar.gz
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-root", default=str(ROOT / "results"))
    parser.add_argument("--output", default="ping_paper_results.tar.gz")
    args = parser.parse_args()
    results = Path(args.results_root).resolve()
    output = Path(args.output).resolve()

    with tempfile.TemporaryDirectory() as scratch:
        log = Path(scratch) / "reads.txt"
        log.touch()
        env = dict(os.environ, PING_RECORD_READS=str(log))
        subprocess.run([sys.executable, str(ROOT / "scripts" / "run_paper_notebooks.py"),
                        "--results-root", str(results), "--figures-dir", str(Path(scratch) / "figures"),
                        "--output-dir", str(Path(scratch) / "executed")], check=True, env=env)
        files = sorted(set(log.read_text().split("\n")) - {""})
    with tarfile.open(output, "w:gz") as tar:
        for rel in files:
            tar.add(results / rel, arcname=rel)
    manifest = output.with_name(output.name.replace(".tar.gz", "") + ".manifest.txt")
    manifest.write_text("\n".join(files) + "\n")
    size = sum((results / rel).stat().st_size for rel in files)
    print(f"{len(files)} files, {size / 1e6:.0f} MB unpacked, {output.stat().st_size / 1e6:.0f} MB packed -> {output}")
    print(f"manifest: {manifest}")


if __name__ == "__main__":
    main()
