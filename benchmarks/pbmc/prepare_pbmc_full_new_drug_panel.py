#!/usr/bin/env python3
"""Prepare full PBMC drug-profiling inputs for PING new-drug prediction.

GOTCHA: to regenerate the full panel used by the paper's new-drug benchmarks, run
with ``--query-pubchem --include-pairs`` (PubChem lookups need network access).
Both flags default to OFF. Without ``--query-pubchem`` only drugs with a local
SMILES resolve (~49 of ~514), and without ``--include-pairs`` all drug-pair targets
are dropped -- producing a degenerate singles-only panel of ~44 fingerprinted drugs
rather than the intended ~495 singles + pairs. If the emitted
``full_panel_descriptor_metadata.csv`` has only tens of single-drug rows and no
pair rows, it was built without these flags. See ``summary.json``
(``n_descriptor_drugs``, ``include_pairs``) to confirm.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
import unicodedata
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem

from run_chemcpa_pbmc_drug_panel import SMILES as PANEL_SMILES


MULT_RE = re.compile(r"_MULT-[^_]+$")
TIME_RE = re.compile(r"^\d+(?:\.\d+)?\s*hr\s*_?TC$", re.IGNORECASE)
DOSE_RE = re.compile(r"(?:^|_|\s)\d+(?:\.\d+)?\s*(?:nM|uM|um|mM|µM)(?:_|$|\s)", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--responses",
        required=True,
        help="Full-panel PING condition-by-program response CSV.",
    )
    parser.add_argument("--output-dir", default="pbmc_drug_profiling_descriptor_inputs")
    parser.add_argument("--fingerprint-bits", type=int, default=512)
    parser.add_argument("--query-pubchem", action="store_true")
    parser.add_argument("--pubchem-cache", default=None)
    parser.add_argument("--pubchem-limit", type=int, default=0, help="Maximum new PubChem queries; 0 means no limit.")
    parser.add_argument("--pubchem-sleep", type=float, default=0.15)
    parser.add_argument("--curl-timeout", type=int, default=20)
    parser.add_argument(
        "--include-pairs",
        action="store_true",
        help="Include simple two-drug combination conditions when both component drugs have descriptors.",
    )
    parser.add_argument(
        "--local-smiles",
        default="external/chemCPA-main/embeddings/trapnell_drugs_smiles.csv",
        help="Local name,SMILES[,category] table used before PubChem.",
    )
    return parser.parse_args()


def normalize_name(name: str) -> str:
    value = unicodedata.normalize("NFKD", str(name)).replace("（", "(").replace("）", ")")
    value = re.sub(r"\([^)]*\)", "", value)
    value = value.replace("?", "")
    value = value.replace("–", "-").replace("—", "-")
    value = re.sub(r"\s+", " ", value).strip().lower()
    value = re.sub(r"[^a-z0-9+\- ]+", "", value)
    return value


def display_name(name: str) -> str:
    value = unicodedata.normalize("NFKD", str(name)).replace("（", "(").replace("）", ")")
    value = re.sub(r"\([^)]*\)", "", value)
    value = value.replace("?", "")
    value = re.sub(r"\s+", " ", value).strip()
    return value


def strip_batch(condition_id: str) -> str:
    return MULT_RE.sub("", str(condition_id))


def remove_cd3_suffix(sample_id: str) -> tuple[str, bool]:
    match = re.search(r"_CD3(?:_\d+)?$", sample_id)
    if match is None:
        return sample_id, False
    return sample_id[: match.start()], True


def is_control(sample_id: str) -> bool:
    return sample_id.upper().startswith("CONTROL")


def is_timecourse(name: str) -> bool:
    return TIME_RE.match(name.strip()) is not None


def has_dose_token(name: str) -> bool:
    return DOSE_RE.search(name) is not None


def simple_parts(condition_id: str) -> tuple[str, bool, list[str], str]:
    sample_id = strip_batch(condition_id)
    if is_control(sample_id):
        return sample_id, sample_id.endswith("_CD3"), [], "control"
    base, cd3 = remove_cd3_suffix(sample_id)
    if is_timecourse(base) or has_dose_token(base):
        return sample_id, cd3, [], "excluded"
    parts = base.split("_")
    if len(parts) == 1 and parts[0].strip():
        return sample_id, cd3, [parts[0].strip()], "single"
    if len(parts) == 2 and all(part.strip() for part in parts):
        return sample_id, cd3, [part.strip() for part in parts], "pair"
    return sample_id, cd3, [], "excluded"


def read_response_ids(path: str | Path) -> list[str]:
    ids = pd.read_csv(path, usecols=[0]).iloc[:, 0].astype(str).tolist()
    if len(ids) != len(set(ids)):
        raise ValueError("Response matrix condition IDs are not unique")
    return ids


def load_local_smiles(path: str | Path) -> dict[str, dict[str, str]]:
    rows: list[dict[str, str]] = []
    local_path = Path(path)
    if local_path.exists():
        frame = pd.read_csv(local_path, header=None)
        if frame.shape[1] < 2:
            raise ValueError(f"Local SMILES file {path} must have at least two columns")
        for _, row in frame.iterrows():
            rows.append(
                {
                    "drug": str(row.iloc[0]).strip(),
                    "smiles": str(row.iloc[1]).strip(),
                    "source": "local_trapnell",
                }
            )
    for drug, smiles in PANEL_SMILES.items():
        rows.append({"drug": str(drug), "smiles": str(smiles), "source": "local_pbmc_panel"})

    out: dict[str, dict[str, str]] = {}
    for row in rows:
        key = normalize_name(row["drug"])
        if not key or key in out:
            continue
        out[key] = row
    return out


def load_cache(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    frame = pd.read_csv(path)
    required = {"alias", "query", "smiles", "source", "status"}
    if not required.issubset(frame.columns):
        return {}
    return {str(row["alias"]): {key: str(row[key]) for key in required} for _, row in frame.iterrows()}


def write_cache(path: Path, cache: dict[str, dict[str, str]]) -> None:
    rows = [cache[key] for key in sorted(cache)]
    pd.DataFrame(rows, columns=["alias", "query", "smiles", "source", "status"]).to_csv(path, index=False)


def query_candidates(alias: str) -> list[str]:
    candidates = []
    for candidate in [alias, display_name(alias)]:
        candidate = candidate.strip()
        if candidate and candidate not in candidates:
            candidates.append(candidate)
    return candidates


def pubchem_smiles(alias: str, timeout: int, sleep_seconds: float) -> tuple[str, str] | None:
    for candidate in query_candidates(alias):
        url = (
            "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
            f"{quote(candidate, safe='')}/property/CanonicalSMILES/TXT"
        )
        result = subprocess.run(
            ["curl", "-L", "--fail", "--silent", "--show-error", "--max-time", str(timeout), url],
            check=False,
            capture_output=True,
            text=True,
        )
        time.sleep(sleep_seconds)
        if result.returncode == 0:
            smiles = result.stdout.strip().splitlines()[0].strip()
            if smiles:
                return smiles, candidate
    return None


def canonicalize_smiles(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def morgan_fingerprint(smiles: str, n_bits: int) -> np.ndarray | None:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=n_bits)
    arr = np.zeros((n_bits,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def resolve_aliases(
    aliases: list[str],
    local_smiles: dict[str, dict[str, str]],
    cache_path: Path,
    args: argparse.Namespace,
) -> tuple[dict[str, dict[str, str]], pd.DataFrame]:
    cache = load_cache(cache_path)
    resolved: dict[str, dict[str, str]] = {}
    rows = []
    new_queries = 0

    for alias in sorted(set(aliases)):
        key = normalize_name(alias)
        hit = local_smiles.get(key)
        if hit is not None:
            smiles = canonicalize_smiles(hit["smiles"])
            if smiles is not None:
                resolved[alias] = {
                    "drug": hit["drug"],
                    "alias": alias,
                    "smiles": smiles,
                    "source": hit["source"],
                    "query": hit["drug"],
                }
                rows.append({**resolved[alias], "status": "resolved"})
                continue

        cached = cache.get(alias)
        if cached is not None and cached.get("status") == "resolved":
            smiles = canonicalize_smiles(cached.get("smiles", ""))
            if smiles is not None:
                resolved[alias] = {
                    "drug": display_name(alias),
                    "alias": alias,
                    "smiles": smiles,
                    "source": cached.get("source", "pubchem_cache"),
                    "query": cached.get("query", alias),
                }
                rows.append({**resolved[alias], "status": "resolved"})
                continue
        if cached is not None and cached.get("status") == "missing" and not args.query_pubchem:
            rows.append({"drug": display_name(alias), "alias": alias, "smiles": "", "source": "cache", "query": "", "status": "missing"})
            continue

        if args.query_pubchem and (args.pubchem_limit <= 0 or new_queries < args.pubchem_limit):
            fetched = pubchem_smiles(alias, args.curl_timeout, args.pubchem_sleep)
            new_queries += 1
            if fetched is not None:
                smiles, query = fetched
                smiles = canonicalize_smiles(smiles)
                if smiles is not None:
                    row = {
                        "alias": alias,
                        "query": query,
                        "smiles": smiles,
                        "source": "pubchem",
                        "status": "resolved",
                    }
                    cache[alias] = row
                    write_cache(cache_path, cache)
                    resolved[alias] = {
                        "drug": display_name(alias),
                        "alias": alias,
                        "smiles": smiles,
                        "source": "pubchem",
                        "query": query,
                    }
                    rows.append({**resolved[alias], "status": "resolved"})
                    continue
            cache[alias] = {
                "alias": alias,
                "query": "|".join(query_candidates(alias)),
                "smiles": "",
                "source": "pubchem",
                "status": "missing",
            }
            write_cache(cache_path, cache)

        rows.append({"drug": display_name(alias), "alias": alias, "smiles": "", "source": "", "query": "", "status": "missing"})

    return resolved, pd.DataFrame(rows)


def make_unique_drug_names(resolved: dict[str, dict[str, str]]) -> dict[str, str]:
    name_by_smiles: dict[str, str] = {}
    counts: dict[str, int] = {}
    alias_to_drug: dict[str, str] = {}
    for alias, item in sorted(resolved.items()):
        smiles = item["smiles"]
        if smiles in name_by_smiles:
            alias_to_drug[alias] = name_by_smiles[smiles]
            continue
        base = item["drug"].strip() or display_name(alias)
        count = counts.get(base, 0)
        counts[base] = count + 1
        name = base if count == 0 else f"{base} [{count + 1}]"
        name_by_smiles[smiles] = name
        alias_to_drug[alias] = name
    return alias_to_drug


def build_metadata(condition_ids: list[str], resolved: dict[str, dict[str, str]], alias_to_drug: dict[str, str], include_pairs: bool) -> pd.DataFrame:
    rows = []
    for condition_id in condition_ids:
        original_sample_id, cd3, parts, role = simple_parts(condition_id)
        if role == "control":
            rows.append(
                {
                    "sample_id": condition_id,
                    "panel_role": "control",
                    "drug_a": "",
                    "drug_b": "",
                    "drug_category_a": "",
                    "drug_category_b": "",
                    "drug_set": "",
                    "source_sample_id": original_sample_id,
                    "cd3": cd3,
                }
            )
            continue
        if role == "single" and parts[0] in resolved:
            drug = alias_to_drug[parts[0]]
            rows.append(
                {
                    "sample_id": condition_id,
                    "panel_role": "single",
                    "drug_a": drug,
                    "drug_b": "",
                    "drug_category_a": resolved[parts[0]]["source"],
                    "drug_category_b": "",
                    "drug_set": drug,
                    "source_sample_id": original_sample_id,
                    "cd3": cd3,
                }
            )
        elif include_pairs and role == "pair" and all(part in resolved for part in parts):
            drugs = sorted([alias_to_drug[part] for part in parts])
            rows.append(
                {
                    "sample_id": condition_id,
                    "panel_role": "pair",
                    "drug_a": drugs[0],
                    "drug_b": drugs[1],
                    "drug_category_a": resolved[parts[0]]["source"],
                    "drug_category_b": resolved[parts[1]]["source"],
                    "drug_set": "+".join(drugs),
                    "source_sample_id": original_sample_id,
                    "cd3": cd3,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cache_path = Path(args.pubchem_cache) if args.pubchem_cache else out / "pubchem_smiles_cache.csv"

    condition_ids = read_response_ids(args.responses)
    alias_rows = []
    aliases = []
    for condition_id in condition_ids:
        source_sample_id, cd3, parts, role = simple_parts(condition_id)
        for part in parts:
            aliases.append(part)
        alias_rows.append(
            {
                "condition_id": condition_id,
                "source_sample_id": source_sample_id,
                "cd3": cd3,
                "parsed_role": role,
                "parsed_parts": ";".join(parts),
            }
        )

    local_smiles = load_local_smiles(args.local_smiles)
    resolved, coverage = resolve_aliases(aliases, local_smiles, cache_path, args)
    alias_to_drug = make_unique_drug_names(resolved)
    metadata = build_metadata(condition_ids, resolved, alias_to_drug, args.include_pairs)

    smiles_rows = []
    for alias, item in resolved.items():
        drug = alias_to_drug[alias]
        smiles_rows.append(
            {
                "drug": drug,
                "alias": alias,
                "query": item["query"],
                "smiles": item["smiles"],
                "source": item["source"],
            }
        )
    smiles_frame = pd.DataFrame(smiles_rows).drop_duplicates("drug").sort_values("drug")

    fp_rows = []
    fp_index = []
    for _, row in smiles_frame.iterrows():
        fp = morgan_fingerprint(str(row["smiles"]), args.fingerprint_bits)
        if fp is None:
            continue
        fp_rows.append(fp)
        fp_index.append(str(row["drug"]))
    descriptor_frame = pd.DataFrame(fp_rows, index=fp_index)

    pd.DataFrame(alias_rows).to_csv(out / "condition_parse_summary.csv", index=False)
    coverage.to_csv(out / "drug_descriptor_coverage.csv", index=False)
    metadata.to_csv(out / "full_panel_descriptor_metadata.csv", index=False)
    smiles_frame.to_csv(out / "drug_smiles.csv", index=False)
    descriptor_frame.to_csv(out / "drug_morgan_fingerprints.csv")

    role_counts = metadata["panel_role"].value_counts().to_dict() if not metadata.empty else {}
    parsed_counts = pd.Series([row["parsed_role"] for row in alias_rows]).value_counts().to_dict()
    summary = {
        "responses": args.responses,
        "output_dir": str(out),
        "query_pubchem": bool(args.query_pubchem),
        "pubchem_cache": str(cache_path),
        "fingerprint_bits": int(args.fingerprint_bits),
        "n_response_conditions": int(len(condition_ids)),
        "parsed_role_counts": {str(key): int(value) for key, value in parsed_counts.items()},
        "n_candidate_aliases": int(len(set(aliases))),
        "n_resolved_aliases": int(coverage["status"].eq("resolved").sum()) if not coverage.empty else 0,
        "n_missing_aliases": int(coverage["status"].eq("missing").sum()) if not coverage.empty else 0,
        "n_descriptor_drugs": int(descriptor_frame.shape[0]),
        "metadata_role_counts": {str(key): int(value) for key, value in role_counts.items()},
        "include_pairs": bool(args.include_pairs),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))

    # Guard against silently writing a degenerate panel (see the
    # module GOTCHA docstring): without --query-pubchem, alias resolution
    # falls back to the small local SMILES table alone and starves the panel
    # (~44 of ~514 drugs). Fail loudly rather
    # than writing an output that looks complete but isn't.
    if not args.query_pubchem and summary["n_candidate_aliases"] > 0:
        resolved_fraction = summary["n_resolved_aliases"] / summary["n_candidate_aliases"]
        if resolved_fraction < 0.5:
            raise SystemExit(
                f"Only resolved {summary['n_resolved_aliases']}/{summary['n_candidate_aliases']} "
                "drug aliases (local SMILES table only). Pass --query-pubchem (requires network "
                "access) to resolve the full panel -- see this module's GOTCHA docstring."
            )
    if not args.include_pairs and parsed_counts.get("pair", 0) > 0:
        print(
            f"WARNING: {parsed_counts['pair']} pair conditions were parsed but dropped from "
            "full_panel_descriptor_metadata.csv because --include-pairs was not set."
        )


if __name__ == "__main__":
    main()
