"""The paper notebooks: well-formed, consistent with the helper modules, and (given results) executable."""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("0*.ipynb"))
sys.path.insert(0, str(ROOT / "benchmarks" / "helpers"))


def code_cells(path: Path) -> list[str]:
    nb = json.loads(path.read_text())
    assert nb["nbformat"] == 4
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_notebooks_exist():
    assert len(NOTEBOOKS) == 7


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_cells_parse_and_start_with_setup(path: Path):
    cells = code_cells(path)
    assert "from paper_setup import" in cells[0]
    for source in cells:
        ast.parse(source)


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_helper_names_exist(path: Path):
    """Every ``pf.<name>`` / ``pt.<name>`` a notebook uses is defined by the helper modules."""
    pytest.importorskip("matplotlib")
    import paper_figures as pf
    import paper_tables as pt

    source = "\n".join(code_cells(path))
    for module, alias in ((pf, "pf"), (pt, "pt")):
        for name in set(re.findall(rf"(?<![\w.]){alias}\.([A-Za-z_]\w*)", source)):
            assert hasattr(module, name), f"{path.name}: {alias}.{name} is not defined"


def test_readme_lists_every_notebook():
    readme = (ROOT / "notebooks" / "README.md").read_text()
    for path in NOTEBOOKS:
        assert path.name in readme


def test_summary_table():
    pytest.importorskip("matplotlib")
    import paper_figures as pf

    table = pf.summary_table({"A": {"mean_cosine": 0.91234, "rrmse": 0.4, "n_conditions": 7},
                              "B": {"mean_cosine": 0.5, "rrmse": 0.9, "n_conditions": 7}}, {"A": 75.0})
    assert list(table.index) == ["A", "B"]
    assert table.loc["A", "mean_cosine"] == 0.912
    assert table.loc["A", "wall_clock"] == "1.2m" and table.loc["B", "wall_clock"] == ""
    assert "global_r2" not in table.columns


@pytest.mark.skipif(not os.environ.get("PING_RESULTS_ROOT"),
                    reason="set PING_RESULTS_ROOT to a results tree (e.g. results) to execute")
def test_notebooks_execute(tmp_path: Path):
    pytest.importorskip("nbclient")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "run_paper_notebooks.py"),
                    "--results-root", os.environ["PING_RESULTS_ROOT"], "--figures-dir", str(tmp_path / "figures"),
                    "--output-dir", str(tmp_path / "executed")], check=True)
    assert len(list((tmp_path / "figures").rglob("*.pdf"))) == 34
