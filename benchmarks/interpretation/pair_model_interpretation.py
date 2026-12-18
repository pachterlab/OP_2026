#!/usr/bin/env python3
"""Interpretation of PING's pair model, identically for drugs and genes (paper: Results, "Reading the pair model";
interpretation figures).

Each entity's change in combination is t_e = (c0 - 1) d_e + v_e, the same for every partner
(``PairModelFit.entity_changes``). Per dataset, on the unified ground truth, over all pairs whose two singles are
profiled, with the pair model fit as in the benchmarks (hyperparameters by exact leave-one-pair-out error, each pair's
measurement variance included), in the precision metric:

* full-data fit: c0; per entity cos(t_e, d_e), ||t_e|| / ||d_e||, ||v_e|| / ||d_e|| and its number of pairs;
* held-out validation (leave-one-combination-out): per pair, the cosine of the predicted departure from additivity
  (prediction - (d_A + d_B)) with the observed departure, against the same with predictions matched to random other
  pairs (``ping.predict.reporting.permutation_pvalue``, 10,000 permutations); the share of the departure energy
  removed, also for the shared retention alone (c0 only, v = 0, fit in-fold) and for the oracle per-pair scalar (an upper bound for any pure rescaling);
* stability: cosine between each entity's t_e fit on all pairs and refit without each one of its pairs.

Writes to --output-dir: summary.csv; per dataset entities_<ds>.csv, entity_change_<ds>.csv, pairs_<ds>.csv and the
held-out departures departures_{observed,predicted}_<ds>.csv (pairs x programs, index "A|B") the figures plot.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pair_problems import DATASETS, load_pair_problem  # noqa: E402

from ping.metrics import cosine, precision_cosine, precision_norm  # noqa: E402
from ping.predict import fit_pair_model, loco_pair_predictions  # noqa: E402
from ping.predict.pair_model import precision_root  # noqa: E402
from ping.predict.reporting import permutation_pvalue  # noqa: E402


def removed_share(observed_departure: np.ndarray, departure: np.ndarray) -> float:
    return float(1 - ((observed_departure - departure) ** 2).sum() / (observed_departure**2).sum())


def interpret(problem, rng: np.random.Generator, out: Path) -> dict:
    ds, keys, delta, trip, omega = problem.dataset, problem.keys, problem.singles, problem.triples, problem.precision
    obs, add = problem.observed, problem.additive
    entities = sorted(delta)
    fit = fit_pair_model(delta, trip, **problem.model_inputs)
    t = fit.entity_changes()

    pred, _ = loco_pair_predictions(delta, trip, **problem.model_inputs)
    shared, _ = loco_pair_predictions(delta, trip, corrections=False, **problem.model_inputs)
    d_obs, d_pred, d_shared = obs - add, pred - add, shared - add
    oracle_scale = (add * obs).sum(1) / (add * add).sum(1)
    d_oracle = (oracle_scale[:, None] - 1) * add
    dep_cos = np.array([cosine(d_pred[i], d_obs[i]) for i in range(len(keys))])
    perm = permutation_pvalue(d_obs, d_pred, rng=rng)
    # chance level: each observed departure against every other pair's predicted departure (as the figure draws it)
    null_mean = float(np.nanmean([cosine(d_pred[j], d_obs[i])
                                  for i in range(len(keys)) for j in range(len(keys)) if j != i]))

    stability = {e: [] for e in entities}
    for i, (a, b, _) in enumerate(trip):
        keep = [j for j in range(len(trip)) if j != i]
        refit = fit_pair_model(delta, [trip[j] for j in keep], single_variance=problem.single_variance,
                               pair_variance=[problem.pair_variance[j] for j in keep],
                               precision=omega).entity_changes()
        for e in (a, b):
            stability[e].append(precision_cosine(t[e], refit[e], omega))

    zero = np.zeros(len(problem.programs))
    entity_table = pd.DataFrame(dict(
        entity=entities,
        n_pairs=[sum(e in (a, b) for a, b, _ in trip) for e in entities],
        single_norm=[precision_norm(delta[e], omega) for e in entities],
        cos_change_vs_own=[precision_cosine(t[e], delta[e], omega) for e in entities],
        change_over_own=[precision_norm(t[e], omega) / precision_norm(delta[e], omega) for e in entities],
        correction_over_own=[precision_norm(fit.corrections.get(e, zero), omega) / precision_norm(delta[e], omega)
                             for e in entities],
        stability_median_cos=[np.nanmedian(stability[e]) if stability[e] else np.nan for e in entities]))
    entity_table.sort_values("single_norm", ascending=False).to_csv(out / f"entities_{ds}.csv", index=False)
    pd.DataFrame({e: t[e] for e in entities}, index=problem.programs).T.to_csv(out / f"entity_change_{ds}.csv")
    departure_share = np.linalg.norm(d_obs, axis=1) / np.linalg.norm(obs, axis=1)
    pd.DataFrame(dict(pair=keys, departure_cosine=dep_cos, departure_share=departure_share)).to_csv(
        out / f"pairs_{ds}.csv", index=False)
    pd.DataFrame(d_obs, index=keys, columns=problem.programs).to_csv(out / f"departures_observed_{ds}.csv")
    pd.DataFrame(d_pred, index=keys, columns=problem.programs).to_csv(out / f"departures_predicted_{ds}.csv")
    # Median per-program measurement variance of a training pair (pair response plus its two singles), in the
    # precision metric: the scale against which the estimated unexplained variance sigma2 is read.
    root, _ = precision_root(omega)
    measurement = [np.trace(root @ np.diag(problem.pair_variance[i] + problem.single_variance[a]
                                            + problem.single_variance[b]) @ root) / len(problem.programs)
                   for i, (a, b, _) in enumerate(trip)]
    hyper = {k: v for k, v in fit.hyperparameters().items() if k not in ("c0", "kernel_index")}
    return dict(dataset=ds, n_pairs=len(keys), n_entities=len(entities), c0=fit.c0, **hyper,
                median_measurement_variance=float(np.median(measurement)),
                departure_cosine_mean=float(np.nanmean(dep_cos)), departure_cosine_median=float(np.nanmedian(dep_cos)),
                null_mean=null_mean, perm_p=perm["permutation_pvalue_mean_cosine"],
                n_permutations=perm["n_permutations"],
                removed_model=removed_share(d_obs, d_pred), removed_shared_retention=removed_share(d_obs, d_shared),
                removed_oracle_scalar=removed_share(d_obs, d_oracle), departure_share_mean=float(departure_share.mean()),
                stability_median=float(np.nanmedian([x for v in stability.values() for x in v])))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--unified-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--datasets", default=",".join(DATASETS))
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)  # one stream across datasets, in --datasets order
    summary = []
    for ds in args.datasets.split(","):
        summary.append(interpret(load_pair_problem(ds, args.unified_dir), rng, out))
        print(json.dumps(summary[-1]), flush=True)
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    print(pd.DataFrame(summary).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
