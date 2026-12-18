"""Guard: package imports, CLI entrypoints, and `-m` invocations stay runnable.

The workflows and console scripts rely on four things: each top-level module
imports, exposes a callable `main`, the ping.cli entrypoints resolve, and
`python -m ping.X` runs (each package has a __main__.py).
"""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

IMPORTABLE_MODULES = [
    "ping.fit",
    "ping.predict",
    "ping.nmf_rank",
    "ping.metrics",
    "ping.annotate",
]

MAIN_MODULES = ["ping.fit", "ping.predict", "ping.nmf_rank", "ping.annotate"]

CLI_ENTRYPOINTS = ["fit_main", "predict_main", "nmf_rank_main", "annotate_main"]

_SRC = Path(__file__).resolve().parents[1] / "src"


@pytest.mark.parametrize("module", IMPORTABLE_MODULES)
def test_module_imports(module):
    importlib.import_module(module)


@pytest.mark.parametrize("module", MAIN_MODULES)
def test_module_exposes_callable_main(module):
    imported = importlib.import_module(module)
    assert callable(getattr(imported, "main", None)), f"{module}.main is not callable"


def test_cli_entrypoints_resolve():
    cli = importlib.import_module("ping.cli")
    for name in CLI_ENTRYPOINTS:
        assert callable(getattr(cli, name, None)), f"ping.cli.{name} is not callable"


@pytest.mark.skipif(
    sys.version_info < (3, 9),
    reason="CLI parse_args uses argparse.BooleanOptionalAction (Python 3.9+)",
)
@pytest.mark.parametrize("module", MAIN_MODULES)
def test_module_help_runs(module):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_SRC) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-m", module, "--help"],
        capture_output=True,
        env=env,
        cwd=str(_SRC.parent),
    )
    assert result.returncode == 0, result.stderr.decode()[-2000:]
