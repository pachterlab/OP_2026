#!/usr/bin/env python3
"""One ground truth for every pair task, drug or genetic: the expected matched-control response
(ping.predict.expected_matched_response) of every perturbation -- each single entity and each pair -- on the program
scores PING models, matched on batch and, where annotated, cell type.

A perturbation is the set of entities applied (one drug/gene, or two); every cell carrying the same set is pooled,
whatever its sample ID. For the genetic screens, --pool-conditions-csv restricts the perturbations written to the
benchmark's condition pool (GEARS's split file). Writes, per dataset, to results/_unified/:
  <ds>_responses.csv     perturbation key ("A" or "A|B", entities sorted) x programs
  <ds>_perturbations.csv key, role (single/pair), entity_a, entity_b, n_cells, reference_factor
  <ds>_pooled_var.csv    pooled within-condition program variance, as the benchmark scripts estimate it (drugs: cells
                         around their sample mean, single and pair samples; genes: around their condition mean, the
                         pool's conditions and the control), for EB shrinkage:
                         Var(response) = var * (1/n_cells + reference_factor)
Run from the repository root."""
import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from ping.fit import cell_residual_precision
from ping.predict import condition_summaries, expected_matched_responses

OUT = Path("results/_unified")  # <ds>_condition_responses.csv: condition ID -> its perturbation's response
DATASETS = {
    "pbmc": dict(h5ad="data/pbmc_drug_panel_ping_program_scores.h5ad", kind="drug", batch="batch",
                 cell_type="cell_type_coarse"),
    "k562_crispra": dict(h5ad="data/norman_ping_program_scores_logcp10k.h5ad", kind="gene",
                         batch="gemgroup", cell_type="cell_type"),
    "k562_crispri": dict(h5ad="data/gse146194_ping_program_scores_logcp10k.h5ad",
                         kind="gene", batch="gemgroup", cell_type="cell_type"),
}


def perturbation_keys(obs: pd.DataFrame, kind: str) -> np.ndarray:
    """'' for control cells, else the sorted entity set joined by '|'."""
    if kind == "drug":
        ents = zip(obs["drug_a"].astype(str), obs["drug_b"].astype(str))
        ctrl = obs["panel_role"].astype(str).eq("control").to_numpy()
    else:
        ents = (c.split("+") for c in obs["condition"].astype(str))
        ctrl = obs["control"].astype(str).eq("1").to_numpy()
    keys = ["|".join(sorted(e for e in es if e and e != "ctrl" and e != "nan")) for es in ents]
    return np.where(ctrl, "", np.asarray(keys, dtype=object))


def pool_keys(split_conditions_csv: str) -> set[str]:
    """Perturbation keys of the conditions in a GEARS split file (the benchmark's condition pool)."""
    conds = pd.read_csv(split_conditions_csv)["condition"].astype(str)
    return {"|".join(sorted(e for e in c.split("+") if e != "ctrl")) for c in conds} - {""}


def build(name: str, spec: dict, pool: set[str] | None = None) -> None:
    a = ad.read_h5ad(spec["h5ad"])
    key = perturbation_keys(a.obs, spec["kind"])
    a.obs["_perturbation"] = key
    ctrl = np.flatnonzero(key == "")
    index = {k: np.flatnonzero(key == k) for k in pd.unique(key) if k}
    if pool is not None:
        # The benchmarks never see the conditions GEARS's loader drops (genes absent from its GO graph), so they
        # are not written here either; the variance and precision below are still estimated from every cell.
        dropped = sorted(set(index) - pool)
        missing = sorted(pool - set(index))
        if missing:
            raise ValueError(f"{name}: {len(missing)} pool conditions are not in the program scores, e.g. {missing[:5]}")
        print(f"{name}: {len(dropped)} perturbations outside the benchmark pool not written: {dropped}", flush=True)
        index = {k: v for k, v in index.items() if k in pool}
    keys = sorted(index)
    responses, n_cells, factors = expected_matched_responses(a, keys, ctrl, "_perturbation", spec["batch"],
                                                             spec["cell_type"])
    rows, meta = {}, []
    for k, r, n, f in zip(keys, responses, n_cells, factors):
        rows[k] = r
        ents = k.split("|")
        meta.append(dict(key=k, role="single" if len(ents) == 1 else "pair", entity_a=ents[0],
                         entity_b=ents[1] if len(ents) > 1 else "", n_cells=int(n), reference_factor=f))
    progs = list(map(str, a.var_names))
    resp = pd.DataFrame(rows, index=progs).T
    X = np.asarray(a.X, dtype=np.float64)
    cond_col = "sample_id" if spec["kind"] == "drug" else "condition"
    cond = a.obs[cond_col].astype(str).to_numpy()
    # the EB sampling variance of the benchmark scripts (drug_pair_loco.py, run_gears_norman_ping.py), so the
    # interpretation analyses shrink the single effects exactly as the benchmarks do
    in_var = key != "" if spec["kind"] == "drug" else np.isin(key, [""] + list(index))
    _, pooled, _ = condition_summaries(a, sorted(set(cond[in_var])), cond_col)
    OUT.mkdir(parents=True, exist_ok=True)
    resp.to_csv(OUT / f"{name}_responses.csv")
    pd.DataFrame(meta).to_csv(OUT / f"{name}_perturbations.csv", index=False)
    pd.Series(pooled, index=progs, name="pooled_var").to_csv(OUT / f"{name}_pooled_var.csv")
    # the pooled Gaussian model's precision (within-condition cell residuals), the pair model's metric: the same
    # estimate the benchmark scripts make from these cells
    precision, _ = cell_residual_precision(X, cond)
    pd.DataFrame(precision, index=progs, columns=progs).to_csv(OUT / f"{name}_precision.csv")
    # every condition ID keyed to its perturbation's response, for scripts that score by condition ID
    # (--canonical-observed); conditions sharing a perturbation share its pooled response
    cmap = pd.Series(key, index=cond).groupby(level=0).first()
    cmap = cmap[cmap.isin(resp.index)]
    resp.loc[cmap.to_numpy()].set_axis(cmap.index).to_csv(OUT / f"{name}_condition_responses.csv")
    m = pd.DataFrame(meta)
    print(f"{name}: {int((m.role == 'single').sum())} singles, {int((m.role == 'pair').sum())} pairs, "
          f"{len(ctrl)} control cells; {resp.shape[1]} programs", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", default=",".join(DATASETS))
    p.add_argument("--pool-conditions-csv", default=None,
                   help="GEARS gears_split_conditions.csv of a genetic screen: write only the perturbations in its "
                        "condition list, the pool every genetic benchmark uses. One dataset per call.")
    args = p.parse_args()
    names = args.datasets.split(",")
    if args.pool_conditions_csv and len(names) != 1:
        p.error("--pool-conditions-csv applies to one dataset")
    pool = pool_keys(args.pool_conditions_csv) if args.pool_conditions_csv else None
    for name in names:
        build(name, DATASETS[name], pool)


if __name__ == "__main__":
    main()
