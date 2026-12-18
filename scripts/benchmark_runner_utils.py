"""Shared utilities for benchmark runner scripts."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path


def method_env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", "/private/tmp/mpl_dspin")
    env.setdefault("NUMBA_CACHE_DIR", "/private/tmp/numba_dspin")
    env.setdefault("PYTHONPYCACHEPREFIX", "/private/tmp/pycache_dspin")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    return env


def run_command(command: list[str], env: dict[str, str], expected: Path, rerun: bool) -> None:
    if expected.exists() and not rerun:
        print(f"[skip] {expected}")
        return
    expected.parent.mkdir(parents=True, exist_ok=True)
    print("[run] " + " ".join(command), flush=True)
    subprocess.run(command, check=True, env=env)
