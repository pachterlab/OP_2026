"""Top-level orchestration and dispatch for the ping predict command."""

from __future__ import annotations

import json

from ping.metrics import clean_json
from .args import parse_args
from .modes import (
    run_dosage_interaction,
    run_interaction_pairs,
    run_new_drug_descriptor,
)


def main() -> None:
    args = parse_args()
    if args.command == "dosage-interaction":
        summary = run_dosage_interaction(args)
    elif args.command == "interaction-pairs":
        summary = run_interaction_pairs(args)
    elif args.command == "new-drug-descriptor":
        summary = run_new_drug_descriptor(args)
    else:
        raise ValueError(f"Unknown command: {args.command}")
    print(json.dumps(clean_json(summary), indent=2))
