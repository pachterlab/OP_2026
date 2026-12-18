"""scripts/reproduce_results.py: per-step conda envs, GPU-step filtering and the provenance record."""

import json
import subprocess
import sys
from pathlib import Path

RUNNER = Path(__file__).resolve().parents[1] / "scripts" / "reproduce_results.py"


def _workflows(tmp_path: Path) -> Path:
    steps = [
        {"name": "cpu-step", "outputs": ["{results_root}/cpu.txt"],
         "command": ["{python}", "-c", "import sys; open(sys.argv[1], 'w').write(sys.executable)", "{results_root}/cpu.txt"]},
        {"name": "gpu-step", "gpu": True, "outputs": ["{results_root}/gpu.txt"],
         "command": ["{python}", "-c", "open(__import__('sys').argv[1], 'w').write('gpu')", "{results_root}/gpu.txt"]},
        {"name": "env-step", "conda_env": "other", "outputs": ["{results_root}/env.txt"],
         "command": ["{python}", "-c", "import sys; open(sys.argv[1], 'w').write(sys.executable)", "{results_root}/env.txt"]},
    ]
    path = tmp_path / "workflows.json"
    path.write_text(json.dumps({"workflows": [{"name": "demo", "groups": ["demo"], "steps": steps}]}))
    return path


def _run(tmp_path: Path, *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(RUNNER), "--workflow-file", str(_workflows(tmp_path)), "--results-root", str(tmp_path / "res"),
         "--env-python", f"other={sys.executable}", "run", "demo", *extra],
        capture_output=True, text=True, check=True)


def test_gpu_steps_filter(tmp_path):
    _run(tmp_path, "--gpu-steps", "skip")
    assert (tmp_path / "res" / "cpu.txt").exists() and not (tmp_path / "res" / "gpu.txt").exists()
    _run(tmp_path, "--gpu-steps", "only")
    assert (tmp_path / "res" / "gpu.txt").exists()


def test_conda_env_resolution_and_provenance(tmp_path):
    _run(tmp_path)
    assert (tmp_path / "res" / "env.txt").read_text() == sys.executable  # --env-python override used
    record = json.loads((tmp_path / "res" / "_workflow_provenance" / "demo" / "env-step.json").read_text())
    assert record["conda_env"] == "other" and record["returncode"] == 0 and record["command"][0] == sys.executable
    assert {"host", "started", "elapsed_seconds", "commit"} <= set(record)


def test_conda_env_default_path(tmp_path):
    out = subprocess.run(
        [sys.executable, str(RUNNER), "--workflow-file", str(_workflows(tmp_path)), "--results-root", str(tmp_path / "res"),
         "--conda-root", "/opt/conda", "run", "demo", "--only-step", "env-step", "--dry-run"],
        capture_output=True, text=True, check=True).stdout
    assert "/opt/conda/envs/other/bin/python" in out


def test_every_workflow_step_expands(tmp_path):
    """Every step of the real workflow file expands with the runner's placeholders (a literal {name} template
    meant for a script must be escaped as {{name}})."""
    out = subprocess.run([sys.executable, str(RUNNER), "--results-root", str(tmp_path), "run", "all", "--dry-run"],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
