#!/usr/bin/env python3
"""Prepare derived PING analysis inputs from downloaded raw data."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent


PREP_STEPS: list[dict[str, Any]] = [
    {
        "name": "pbmc-drug-panel-cd3",
        "groups": ["all", "pbmc", "focused"],
        "description": "Extract the focused CD3 PBMC drug-combination panel (every gene expressed in >= 10 cells).",
        "outputs": [
            "{data_root}/pbmc_drug_panel_cd3.h5ad",
            "{data_root}/pbmc_drug_panel_cd3.samples.csv",
            "{data_root}/pbmc_drug_panel_cd3.summary.json",
        ],
        "command": [
            "{python}",
            "{project_root}/benchmarks/pbmc/prepare_pbmc_drug_panel.py",
            "--input",
            "{data_root}/drug_profiling_raw_counts.h5ad",
            "--output",
            "{data_root}/pbmc_drug_panel_cd3.h5ad",
            "--sample-metadata-output",
            "{data_root}/pbmc_drug_panel_cd3.samples.csv",
            "--summary-output",
            "{data_root}/pbmc_drug_panel_cd3.summary.json",
            "--cells-per-sample",
            "200",
            "--seed",
            "0",
        ],
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare derived PING input datasets.")
    parser.add_argument("--data-root", default="data", help="Directory containing raw and derived data.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser("list", help="List preparation steps.")
    list_parser.add_argument("selectors", nargs="*", default=["all"])

    run_parser = subparsers.add_parser("run", help="Run preparation steps by name or group.")
    run_parser.add_argument("selectors", nargs="*", default=["all"])
    run_parser.add_argument("--dry-run", action="store_true")
    run_parser.add_argument("--rerun", action="store_true", help="Run even if declared outputs exist.")

    return parser.parse_args()


def context(args: argparse.Namespace) -> dict[str, str]:
    return {
        "python": sys.executable,
        "project_root": str(PROJECT_ROOT),
        "data_root": str((PROJECT_ROOT / args.data_root).resolve() if not Path(args.data_root).is_absolute() else Path(args.data_root).resolve()),
    }


def select_steps(selectors: list[str]) -> list[dict[str, Any]]:
    if not selectors or selectors == ["all"] or "all" in selectors:
        return PREP_STEPS
    by_name = {step["name"]: step for step in PREP_STEPS}
    selected: list[dict[str, Any]] = []
    unknown: list[str] = []
    for selector in selectors:
        if selector in by_name:
            selected.append(by_name[selector])
            continue
        matches = [step for step in PREP_STEPS if selector in step["groups"]]
        if matches:
            selected.extend(matches)
        else:
            unknown.append(selector)
    if unknown:
        known_groups = sorted({group for step in PREP_STEPS for group in step["groups"]})
        raise ValueError(
            "unknown step or group "
            + ", ".join(repr(item) for item in unknown)
            + f"; known groups: {', '.join(known_groups)}"
        )
    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for step in selected:
        if step["name"] not in seen:
            deduped.append(step)
            seen.add(step["name"])
    return deduped


def expand(value: str, ctx: dict[str, str]) -> str:
    return value.format(**ctx)


def expanded_outputs(step: dict[str, Any], ctx: dict[str, str]) -> list[Path]:
    return [Path(expand(output, ctx)) for output in step.get("outputs", [])]


def outputs_exist(step: dict[str, Any], ctx: dict[str, str]) -> bool:
    outputs = expanded_outputs(step, ctx)
    return bool(outputs) and all(path.exists() for path in outputs)


def expanded_command(step: dict[str, Any], ctx: dict[str, str]) -> list[str]:
    return [expand(part, ctx) for part in step["command"]]


def list_steps(steps: list[dict[str, Any]], ctx: dict[str, str]) -> None:
    for step in steps:
        output_text = ", ".join(str(path) for path in expanded_outputs(step, ctx))
        print(f"{step['name']}\t{','.join(step['groups'])}\t{output_text}\t{step['description']}")


def run_steps(steps: list[dict[str, Any]], ctx: dict[str, str], dry_run: bool, rerun: bool) -> None:
    for step in steps:
        command = expanded_command(step, ctx)
        if outputs_exist(step, ctx) and not rerun:
            print(f"[skip] {step['name']} outputs already exist")
            continue
        print("[run] " + " ".join(command))
        if dry_run:
            continue
        for output in expanded_outputs(step, ctx):
            output.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(command, check=True, cwd=PROJECT_ROOT)


def main() -> None:
    args = parse_args()
    ctx = context(args)
    steps = select_steps(getattr(args, "selectors", ["all"]))
    if args.command == "list":
        list_steps(steps, ctx)
        return
    if args.command == "run":
        run_steps(steps, ctx, dry_run=args.dry_run, rerun=args.rerun)
        return
    raise ValueError(f"unknown command: {args.command}")


if __name__ == "__main__":
    main()
