#!/usr/bin/env python3
"""Run named PING reproduction workflows.

Each workflow in ``workflows/reproduction_workflows.json`` is a list of steps; a step is a command (``{python}``,
``{project_root}``, ``{data_root}`` and ``{results_root}`` are expanded), the outputs that mark it done, and
optionally:

* ``conda_env`` -- run the step with that conda environment's interpreter, ``<conda-root>/envs/<env>/bin/python``
  (``{python}`` and ``{env_prefix}`` expand to it; override one env's interpreter with ``--env-python NAME=PATH``).
  Steps without it use the interpreter running this script (the ``ping`` env).
* ``gpu`` -- the step needs a CUDA GPU. ``--gpu-steps skip`` runs everything else and ``--gpu-steps only`` runs just
  these, so CPU and GPU steps can run on different machines against the same results tree.
* ``env`` -- extra environment variables (expanded like the command).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WORKFLOW_FILE = PROJECT_ROOT / "workflows" / "reproduction_workflows.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run reproducible PING validation workflows.")
    parser.add_argument("--workflow-file", default=str(DEFAULT_WORKFLOW_FILE))
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--results-root", default=".")
    parser.add_argument("--conda-root", default="~/miniconda3", help="Conda installation holding the steps' envs.")
    parser.add_argument("--env-python", action="append", default=[], metavar="NAME=PATH",
                        help="Interpreter for one conda env, overriding <conda-root>/envs/NAME/bin/python. Repeatable.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser("list", help="List workflows.")
    list_parser.add_argument("selectors", nargs="*", default=["all"])

    run_parser = subparsers.add_parser("run", help="Run workflows by name or group.")
    run_parser.add_argument("selectors", nargs="*", default=["all"])
    run_parser.add_argument("--dry-run", action="store_true")
    run_parser.add_argument("--rerun", action="store_true")
    run_parser.add_argument(
        "--from-step",
        default=None,
        help="Skip steps until this step name is reached in each selected workflow.",
    )
    run_parser.add_argument(
        "--only-step",
        default=None,
        help="Run only this step name in each selected workflow.",
    )
    run_parser.add_argument("--gpu-steps", choices=["run", "skip", "only"], default="run",
                            help="Whether to run steps marked gpu (skip: CPU steps only; only: GPU steps only).")

    return parser.parse_args()


def load_workflows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    workflows = config.get("workflows", [])
    names = [workflow["name"] for workflow in workflows]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"duplicate workflow names: {duplicates}")
    return workflows


def select_workflows(workflows: list[dict[str, Any]], selectors: list[str]) -> list[dict[str, Any]]:
    if not selectors or selectors == ["all"] or "all" in selectors:
        return workflows
    by_name = {workflow["name"]: workflow for workflow in workflows}
    selected: list[dict[str, Any]] = []
    unknown: list[str] = []
    for selector in selectors:
        if selector in by_name:
            selected.append(by_name[selector])
            continue
        matches = [workflow for workflow in workflows if selector in workflow.get("groups", [])]
        if matches:
            selected.extend(matches)
        else:
            unknown.append(selector)
    if unknown:
        known_groups = sorted({group for workflow in workflows for group in workflow.get("groups", [])})
        raise ValueError(
            "unknown workflow or group "
            + ", ".join(repr(item) for item in unknown)
            + f"; known groups: {', '.join(known_groups)}"
        )
    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for workflow in selected:
        if workflow["name"] not in seen:
            deduped.append(workflow)
            seen.add(workflow["name"])
    return deduped


def context(args: argparse.Namespace) -> dict[str, Any]:
    data_root = Path(args.data_root).expanduser()
    results_root = Path(args.results_root).expanduser()
    if not data_root.is_absolute():
        data_root = PROJECT_ROOT / data_root
    if not results_root.is_absolute():
        results_root = PROJECT_ROOT / results_root
    return {
        "python": sys.executable,
        "env_prefix": str(Path(sys.executable).resolve().parent.parent),
        "project_root": str(PROJECT_ROOT),
        "data_root": str(data_root.resolve()),
        "results_root": str(results_root.resolve()),
        "conda_root": str(Path(args.conda_root).expanduser()),
        "env_python": dict(spec.split("=", 1) for spec in args.env_python),
    }


def step_context(step: dict[str, Any], ctx: dict[str, Any]) -> dict[str, str]:
    """The expansion context for one step: ``{python}`` / ``{env_prefix}`` follow the step's ``conda_env``."""
    out = {k: v for k, v in ctx.items() if isinstance(v, str)}
    env_name = step.get("conda_env")
    if env_name:
        python = ctx["env_python"].get(env_name, str(Path(ctx["conda_root"]) / "envs" / env_name / "bin" / "python"))
        out["python"] = python
        out["env_prefix"] = str(Path(python).parent.parent)
    return out


def expand(value: str, ctx: dict[str, str]) -> str:
    return value.format(**ctx)


def expand_list(values: list[str], ctx: dict[str, str]) -> list[str]:
    return [expand(value, ctx) for value in values]


def output_paths(step: dict[str, Any], ctx: dict[str, Any]) -> list[Path]:
    return [Path(path) for path in expand_list(step.get("outputs", []), step_context(step, ctx))]


def outputs_exist(step: dict[str, Any], ctx: dict[str, Any]) -> bool:
    outputs = output_paths(step, ctx)
    return bool(outputs) and all(path.exists() for path in outputs)


def step_env(step: dict[str, Any], ctx: dict[str, Any]) -> dict[str, str]:
    env = os.environ.copy()
    sctx = step_context(step, ctx)
    for key, value in step.get("env", {}).items():
        env[key] = expand(str(value), sctx)
    return env


def filtered_steps(
    workflow: dict[str, Any],
    from_step: str | None,
    only_step: str | None,
) -> list[dict[str, Any]]:
    steps = workflow.get("steps", [])
    if only_step is not None:
        return [step for step in steps if step["name"] == only_step]
    if from_step is None:
        return steps
    filtered: list[dict[str, Any]] = []
    active = False
    for step in steps:
        if step["name"] == from_step:
            active = True
        if active:
            filtered.append(step)
    return filtered


def list_selected(workflows: list[dict[str, Any]], ctx: dict[str, Any]) -> None:
    for workflow in workflows:
        print(f"{workflow['name']}\t{','.join(workflow.get('groups', []))}\t{workflow.get('description', '')}")
        for step in workflow.get("steps", []):
            status = "ready" if outputs_exist(step, ctx) else "missing"
            outputs = ", ".join(str(path) for path in output_paths(step, ctx))
            tags = ",".join(t for t in (step.get("conda_env", ""), "gpu" if step.get("gpu") else "") if t)
            print(f"  {step['name']}\t{status}\t{tags}\t{outputs}")


def run_selected(
    workflows: list[dict[str, Any]],
    ctx: dict[str, Any],
    dry_run: bool,
    rerun: bool,
    from_step: str | None,
    only_step: str | None,
    gpu_steps: str = "run",
) -> None:
    for workflow in workflows:
        steps = filtered_steps(workflow, from_step, only_step)
        if gpu_steps == "skip":
            steps = [step for step in steps if not step.get("gpu")]
        elif gpu_steps == "only":
            steps = [step for step in steps if step.get("gpu")]
        if not steps:
            print(f"[skip] {workflow['name']} has no selected steps")
            continue
        print(f"[workflow] {workflow['name']}")
        for step in steps:
            command = expand_list(step["command"], step_context(step, ctx))
            if outputs_exist(step, ctx) and not rerun:
                print(f"[skip] {step['name']} outputs already exist")
                continue
            print("[run] " + " ".join(command))
            if dry_run:
                continue
            for output in output_paths(step, ctx):
                output.parent.mkdir(parents=True, exist_ok=True)
            started = time.time()
            result = subprocess.run(command, cwd=PROJECT_ROOT, env=step_env(step, ctx))
            write_provenance(workflow, step, command, ctx, started, result.returncode)
            if result.returncode != 0:
                raise subprocess.CalledProcessError(result.returncode, command)


def git_state() -> dict[str, Any]:
    """Commit, and a hash of uncommitted changes to tracked files (empty when the tree is clean)."""
    def git(*args: str) -> str:
        out = subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True)
        return out.stdout.strip() if out.returncode == 0 else ""

    diff = git("diff", "HEAD")
    return {"commit": git("rev-parse", "HEAD"),
            "uncommitted_diff_sha256": hashlib.sha256(diff.encode()).hexdigest() if diff else ""}


def write_provenance(workflow: dict[str, Any], step: dict[str, Any], command: list[str], ctx: dict[str, Any],
                     started: float, returncode: int) -> None:
    """Record how a step was run: <results-root>/_workflow_provenance/<workflow>/<step>.json (overwritten per run)."""
    out = Path(ctx["results_root"]) / "_workflow_provenance" / workflow["name"] / f"{step['name']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "workflow": workflow["name"], "step": step["name"], "command": command,
        "conda_env": step.get("conda_env", ""), "gpu": bool(step.get("gpu")),
        "env": {key: step_env(step, ctx)[key] for key in step.get("env", {})},
        "outputs": [str(p) for p in output_paths(step, ctx)], "host": socket.gethostname(),
        "started": datetime.fromtimestamp(started, timezone.utc).isoformat(timespec="seconds"),
        "elapsed_seconds": round(time.time() - started, 1), "returncode": returncode, **git_state(),
    }
    out.write_text(json.dumps(record, indent=2) + "\n")


def main() -> None:
    args = parse_args()
    workflows = load_workflows(Path(args.workflow_file))
    selected = select_workflows(workflows, getattr(args, "selectors", ["all"]))
    ctx = context(args)
    if args.command == "list":
        list_selected(selected, ctx)
        return
    if args.command == "run":
        run_selected(
            selected,
            ctx,
            dry_run=args.dry_run,
            rerun=args.rerun,
            from_step=args.from_step,
            only_step=args.only_step,
            gpu_steps=args.gpu_steps,
        )
        return
    raise ValueError(f"unknown command: {args.command}")


if __name__ == "__main__":
    main()
