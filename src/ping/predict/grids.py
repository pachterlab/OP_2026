"""Dosage-grid parsing and drug-combination grid specifications."""

from __future__ import annotations

import argparse
import math
import re

import numpy as np
import pandas as pd


DAS_HAL_RE = re.compile(r"^Dasatinib_(?P<first>[^_]+)_Halcinonide_(?P<second>[^_]+)_CD3(?:_[12])?(?:_COMB-DOS\d+)?$")


MOT_TAC_RE = re.compile(r"^Motolimod_(?P<first>[^_]+)_Tacrolimus_(?P<second>[^_]+)_CD3(?:_COMB-DOS\d+)?$")


GRID_SPECS = {
    "dasatinib_halcinonide": {
        "regex": DAS_HAL_RE,
        "first_drug": "Dasatinib",
        "second_drug": "Halcinonide",
    },
    "motolimod_tacrolimus": {
        "regex": MOT_TAC_RE,
        "first_drug": "Motolimod",
        "second_drug": "Tacrolimus",
    },
}


def dose_value(token: str) -> float:
    return float(token.replace("p", "."))


def dose_label(value: float) -> str:
    if math.isclose(value, round(value)):
        return str(int(round(value)))
    return f"{value:g}".replace(".", "p")


def parse_grid(responses: pd.DataFrame, regex: re.Pattern) -> tuple[pd.DataFrame, dict[tuple[float, float], np.ndarray], dict[tuple[float, float], list[str]]]:
    rows = []
    for sample_id in responses.index.astype(str):
        match = regex.match(sample_id)
        if match is None:
            continue
        rows.append(
            {
                "sample_id": sample_id,
                "first_dose": dose_value(match.group("first")),
                "second_dose": dose_value(match.group("second")),
            }
        )
    metadata = pd.DataFrame(rows)
    if metadata.empty:
        return metadata, {}, {}
    metadata = metadata.sort_values(["first_dose", "second_dose", "sample_id"])
    grid = {}
    samples = {}
    for key, group in metadata.groupby(["first_dose", "second_dose"], observed=False):
        sample_ids = group["sample_id"].astype(str).tolist()
        samples[key] = sample_ids
        grid[key] = responses.loc[sample_ids].mean(axis=0).to_numpy(dtype=float)
    return metadata, grid, samples


def combination_dose_keys(grid: dict[tuple[float, float], np.ndarray]) -> list[tuple[float, float]]:
    """Sorted (first_dose, second_dose) keys where both drugs are present (true combinations)."""
    return sorted(key for key in grid if key[0] > 0 and key[1] > 0)


def single_drug_marginal(
    grid: dict[tuple[float, float], np.ndarray],
    axis: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-drug dose-response marginal for one axis, partner drug held at zero.

    ``axis=0`` returns the first drug's dose-response curve (using
    ``(dose, 0.0)`` keys); ``axis=1`` returns the second drug's (``(0.0,
    dose)`` keys). Doses are returned sorted ascending, and both axes include
    the shared ``(0.0, 0.0)`` control point as their zero-dose anchor.
    """
    if axis == 0:
        doses = sorted(d1 for (d1, d2) in grid if d2 == 0.0)
        responses = np.vstack([grid[(d1, 0.0)] for d1 in doses])
    elif axis == 1:
        doses = sorted(d2 for (d1, d2) in grid if d1 == 0.0)
        responses = np.vstack([grid[(0.0, d2)] for d2 in doses])
    else:
        raise ValueError("axis must be 0 or 1")
    return np.array(doses, dtype=float), responses


def parse_grid_spec(spec: str) -> tuple[str, str, str]:
    parts = spec.split(",", 2)
    if len(parts) != 3:
        raise ValueError(
            f"--grid-spec must be 'FirstDrug,SecondDrug,LABEL_TEMPLATE', got: {spec!r}"
        )
    first_drug, second_drug, template = [p.strip() for p in parts]
    if template.count("{first}") != 1:
        raise ValueError(f"LABEL_TEMPLATE must contain exactly one {{first}} placeholder: {template!r}")
    if template.count("{second}") != 1:
        raise ValueError(f"LABEL_TEMPLATE must contain exactly one {{second}} placeholder: {template!r}")
    return first_drug, second_drug, template


def template_to_regex(template: str) -> re.Pattern:
    segments = re.split(r"(\{first\}|\{second\})", template)
    parts = []
    for segment in segments:
        if segment == "{first}":
            parts.append("(?P<first>[^_]+)")
        elif segment == "{second}":
            parts.append("(?P<second>[^_]+)")
        else:
            parts.append(re.escape(segment))
    return re.compile("^" + "".join(parts) + "$")


def resolve_grid_specs(args: argparse.Namespace) -> dict:
    if not args.grid_specs:
        return GRID_SPECS
    specs = {}
    for spec_str in args.grid_specs:
        first_drug, second_drug, template = parse_grid_spec(spec_str)
        key = f"{first_drug.lower()}_{second_drug.lower()}"
        specs[key] = {
            "regex": template_to_regex(template),
            "first_drug": first_drug,
            "second_drug": second_drug,
            "template": template,
        }
    return specs
