#!/usr/bin/env python3
"""Stratify a genetic-perturbation GEARS benchmark by GEARS's own
combo_seen0 (neither perturbed gene's single-KO was ever seen in training),
combo_seen1 (exactly one gene's single-KO unseen), combo_seen2 (both genes'
single-KOs seen, i.e. the genetic analogue of drug LOCO), and unseen_single
(a truly held-out gene's own single-KO effect) -- four separate groups,
rather than one blended "test_pair" number. combo_seen1 and combo_seen2 are
kept apart because CIPHER/scGen have the same missing-single-KO-information
advantage on combo_seen1 that excludes them from combo_seen0 (see the
fairness comment below).

Dataset-agnostic via ``--dataset {norman,gse146194}``: GSE146194's
GEARS/PING/CIPHER/scGen result directories follow the exact same schema as
Norman's (same underlying scripts, just pointed at GSE146194's data via
``--data-root``/``--adata``/``--ping-dir-name-template``), so only the
per-dataset seed list and result-directory naming are parameterized; the
scoring logic (``score_group``, the fairness split below) is identical for
both.  GSE146194 has no scFoundation-GEARS run and no GEARS-style
MSE/Pearson breakout -- both are skipped automatically when
``--dataset gse146194``.  GSE146194's combo_seen0 (both-unknown) stratum is
empty by construction at every one of its three seeds
(``gse146194_simulation_{7,10,15}_0.75_subgroup.pkl``: 0/0/0 held-out test
conditions), a data-availability limit -- ``score_group`` returns ``None``
for an empty condition list, so this surfaces as "no combo_seen0 rows for
gse146194" rather than an error, matching the paper's "Norman-only" framing
for that stratum (Section~sec:two-new-combo-gene).

Reads each seed's already-computed result directories -- no model is run,
just a regroup of existing per-condition observed/predicted response
matrices using the GEARS subgroup labels saved during those runs.  For
Norman, also includes scFoundation-GEARS
(results/norman_scfoundation_gears_geo/seed{s}), which runs on its own
19,264-gene panel with its own split; scored in its own space, matched with
the other methods only by condition name, not folded into the shared
common-condition sets the other methods use.

GEARS's own result directory only writes raw
observed/predicted_mean_expression.csv, not a control-relative response --
run ``evaluate_gears_ping_metrics.py --gears-dir <dir> --adata <dataset's
processed h5ad> --ctrl-mean-cache <dataset-specific cache path>`` first for
each seed to produce the observed_response.csv/predicted_response.csv that
the gene-to-program projection, and then this script, read.

Uses ping.predict.reporting's canonical metrics_frame/summarize_metric_table
(bootstrap CI + permutation p-value) rather than a hand-rolled per-iteration
copy.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from ping.metrics import strong_effect_mask
from ping.predict.reporting import metrics_frame, summarize_metric_table

# PING's two genetic models (run_gears_norman_ping.py), both PING's pair model shared with drug pairs
# (ping.predict.pair_model) fit on the train-split doubles whose two genes both have a train-split single:
#   PING_MODEL ("go_two_stage_pair_model") -- every held-out condition, for the strata with an unseen gene
#     (combo_seen0/combo_seen1/unseen_single). Each gene's single effect is its observed train single when it has
#     one and otherwise its GO-kernel-ridge extrapolation from the train singles (stage 1); a single-gene condition
#     is predicted by stage 1 alone, a pair by the pair model on those singles (an unseen gene has no correction).
#   PING_ALLPAIRS_MODEL ("pair_model") -- combo_seen2 (both genes' singles in training, the genetic analogue of drug
#     LOCO). Same predictions as PING_MODEL on those pairs.
PING_MODEL = "go_two_stage_pair_model"
PING_ALLPAIRS_MODEL = "pair_model"
# Matches the paper's stated primary configuration for this benchmark
# ("PING used empirical-Bayes response estimates with a Gene Ontology
# gene-similarity kernel", Results/Genetic: Unseen-Gene Prediction) --
# NOT "raw", which is the primary target for new-drug/dosage/drug-pair
# prediction elsewhere in the paper but not for this benchmark.
PING_TARGET = "eb"
GROUPS = {
    "combo_seen0": ("combo_seen0",),
    "combo_seen1": ("combo_seen1",),
    "combo_seen2": ("combo_seen2",),
    # GEARS's DataSplitter(split_type="simulation") holds out a whole gene
    # as ood, so its single-gene ("{gene}+ctrl") condition never appears in
    # training either -- a real unseen-alone test, unlike the combo_seen*
    # groups, which are pair predictions. CIPHER/scGen are not scored here,
    # for the same reason as combo_seen0: they are calibrated from every
    # available single-KO profile regardless of split, so they have no
    # held-out single to test.
    "unseen_single": ("unseen_single",),
    # The full standard-split test-double pool (every held-out pair
    # regardless of stratum). Scored with PING_MODEL
    # (go_two_stage_pair_model), which covers combo_seen0/1/2 uniformly
    # (PING_ALLPAIRS_MODEL needs both genes' train singles), matching
    # ping_gears_methods's choice for the combo_seen0/combo_seen1 blocks
    # below.
    "loco_pool": ("combo_seen0", "combo_seen1", "combo_seen2"),
    # Same condition pool as loco_pool, but for the zero-training-double
    # methods (CIPHER/scGen/PING all-pairs/GEARS all-pairs): unlike
    # loco_pool, these methods' own single-gene calibration is unconditional
    # (every available single, regardless of split), so nothing about this
    # pool needs to be restricted to a model that "works for unseen genes"
    # the way loco_pool's go_two_stage choice does.
    "all_pairs_pool": ("combo_seen0", "combo_seen1", "combo_seen2"),
}

# Per-dataset seed list and result-directory naming.
DATASETS = {
    "norman": dict(
        seeds=(1, 2, 3),
        ping_dir="norman_ping_programs_logcp10k_pairmodel/seed{seed}",
        gears_dir="norman_gears_local_geo/seed{seed}",
        # GEARS's gears_split_subgroup.pkl (read via gears_subgroup_map, the
        # subgroup-label source for EVERY method scored here, not just
        # GEARS) only exists in gears_dir's raw directory, so gears_dir must
        # stay pointed there. This is a SEPARATE pointer, used only to load
        # the observed/predicted response values scored below, from
        # project_gene_response_to_programs.py's projected output (a fixed
        # linear map on the gene-space response, scored against PING's own
        # observed response, as for cipher_raw_dir/scgen_dir).
        gears_projected_dir="norman_gears_local_geo/seed{seed}/projected",
        # CIPHER's native PFlog run: gene space, unprojected, so not
        # coordinate-matched to PING.
        cipher_pflog_dir="norman_cipher_pflog_geo/seed{seed}",
        # CIPHER run with --normalization logcp10k (the normalization PING's
        # program fit uses), projected into program space via
        # project_gene_response_to_programs.py and scored against PING's
        # own relative_response_raw.csv as the --canonical-observed ground
        # truth. Projection is required: cosine is NOT invariant under the
        # (non-orthogonal) gene->program linear map, so an unprojected
        # gene-space score is not comparable with PING's. Despite the key
        # name, this is "CIPHER (logcp10k)", not raw counts.
        cipher_raw_dir="norman_cipher_logcp10k/seed{seed}/projected",
        # scGen run with --normalization logcp10k, projected into program
        # space and scored against PING's own observed response, same as
        # CIPHER above.
        scgen_dir="norman_scgen_logcp10k/seed{seed}/projected",
        # Pre-projection (gene-space) scGen output, used ONLY for the
        # GEARS-style MSE/Top-20-DE-MSE/Pearson table
        # (_gears_style_partially_seen_row below) -- that table is
        # deliberately native-gene-space/same-space-only (MSE is not
        # comparable across response spaces; it is a secondary reference,
        # never for cross-method ranking), so it must NOT read the
        # program-space-projected directory the cosine/RRMSE comparison
        # above uses.
        scgen_geneinput_dir="norman_scgen_logcp10k/seed{seed}",
        scfoundation_dir="norman_scfoundation_gears_geo/seed{seed}",
        # UNLIKE CIPHER/scGen/SAMS-VAE, Scouter uses the literal canonical
        # gears_split_conditions.csv as its own ScouterData.split_Train_Val_
        # Test(test_conds=..., val_conds=...) input with no random
        # supplementation (see run_scouter_norman_ping.py's module
        # docstring) -- so its test set includes held-out unseen_single
        # conditions too, not just combo pairs, giving it the SAME
        # train/test information regime as PING/GEARS/scFoundation-GEARS
        # across all four groups (combo_seen0/1/2 AND unseen_single), not
        # CIPHER/scGen/SAMS-VAE's unconditional-access restriction to
        # combo_seen2 only. Its condition pool is a near-total-but-not-exact
        # subset of the canonical 234 (a handful of conditions are dropped
        # for genes lacking a GenePT embedding), so it gets the same "own
        # condition pool, scored across all four groups independently,
        # matched by condition name only" treatment as scFoundation-GEARS,
        # not five_way_methods.
        scouter_dir="norman_scouter_geo/seed{seed}",
        # Scouter's gene panel is the full 33,694-gene set, so its response
        # projects into program space. Response values scored below come
        # from here instead of scouter_dir; subgroup/condition-name matching
        # is unaffected (keyed off gears_subgroup, from GEARS's raw
        # directory).
        scouter_projected_dir="norman_scouter_geo/seed{seed}/projected",
        # AttentionPert (Bai et al. 2024), run on a method-specific
        # 5,025-gene HVG panel (top-5000 seurat_v3 HVGs from raw counts
        # UNION every perturbed gene), because its O(N^2) dense
        # gene-adjacency OOMs an 8GB GPU on the full 33,694-gene panel and
        # its own paper validated at ~5k-gene scale. Same canonical GEARS
        # split as everyone else (vendors GEARS's DataSplitter and loads the
        # literal shared split cache; the run script hard-verifies 234/234
        # conditions against gears_split_conditions.csv), so it gets the
        # same all-four-groups, own-pool, matched-by-condition-name
        # treatment as scFoundation-GEARS / Scouter -- its narrower gene
        # basis is the disclosed cost; it is scored in its own gene space,
        # unprojected.
        attentionpert_dir="norman_attentionpert_hvg/seed{seed}",
        # run_norman_additive_baseline.py's output, projected into program
        # space: the gene-space baseline is not comparable with PING's
        # program-space numbers unprojected.
        # project_gene_response_to_programs.py must be run for
        # each seed first, with the program basis's
        # gene_program_loadings.csv + gene_nmf_scale.csv as
        # --loadings/--scale.
        additive_dir="norman_additive_baseline_geo/seed{seed}/projected",
        # SAMS-VAE (Bereket & Karaletsos 2023). Scored in its own restricted
        # ~2000-gene HVG panel (`target=gene_space_hvg` in its own summary
        # CSV), not PING's program space or the other baselines' full gene
        # panel.
        samsvae_dir="samsvae_norman_ping/seed{seed}",
        # The genetic All-pairs comparison (zero double-gene training
        # conditions, matching CIPHER/scGen's always-on single-gene
        # calibration): PING/GEARS refit under full single-gene disclosure
        # with no doubles in training (run_norman_ping_all_singles.py /
        # run_gears_norman_all_singles.py).
        ping_allpairs_dir="norman_ping_programs_logcp10k_all_singles/seed{seed}",
        # The program-space-projected directory. Unlike gears_dir, this
        # directory has no split-pickle dependency in this script
        # (all_pairs_pool's condition set is built from the standard split's
        # gears_subgroup), so no separate raw/projected pair of keys is
        # needed.
        gears_allpairs_dir="norman_gears_all_singles/seed{seed}/projected",
        out_csv="results/norman_combo_seen_stratified.csv",
        gears_style_out_csv="results/norman_combo_seen_gears_style_stratified.csv",
    ),
    "gse146194": dict(
        seeds=(7, 10, 15),
        # PING's primary result here is the program-space logcp10k run, not the gene-space
        # reference run (`gse146194_ping_geo_logcp10k/seed{seed}`) that only locks the split.
        ping_dir="gse146194_ping_programs_logcp10k_pairmodel/seed{seed}",
        gears_dir="gse146194_gears_local/seed{seed}",
        # Response VALUES only, as for Norman's equally-named key: gears_dir
        # stays pointed at the raw directory, which holds
        # gears_split_subgroup.pkl.
        gears_projected_dir="gse146194_gears_local/seed{seed}/projected",
        cipher_pflog_dir="gse146194_cipher_pflog/seed{seed}",
        # CIPHER run with --normalization logcp10k (PING's program-fit
        # normalization; this dataset's .X is already
        # logcp10k(layers['counts'])) and projected via
        # project_gene_response_to_programs.py against PING's own
        # relative_response_raw.csv as ground truth, as for Norman.
        cipher_raw_dir="gse146194_cipher_logcp10k/seed{seed}/projected",
        # The scGen run reads --adata's .X
        # (data/geo_gse146194_gears/gse146194/perturb_processed.h5ad), which
        # is already logcp10k-normalized; projected like CIPHER above.
        scgen_dir="gse146194_scgen/seed{seed}/projected",
        # Pre-projection (gene-space) scGen output. Unused here: GSE146194
        # has no GEARS-style MSE/Pearson table.
        scgen_geneinput_dir="gse146194_scgen/seed{seed}",
        scfoundation_dir=None,
        # Projected into program space against PING's own observed
        # response, as for Norman's additive_dir.
        additive_dir="gse146194_additive_baseline/seed{seed}/projected",
        # Same scripts and fairness categories as Norman's entries (samsvae
        # combo_seen2-only; scouter all four groups on the canonical split):
        # GSE146194's data layout mirrors Norman's (same condition-string
        # format, same layers['counts'], same gears_split_conditions.csv/
        # gears_split_subgroup.pkl schema per seed). The categories are
        # assumed to carry over by the same GEARS DataSplitter/ScouterData
        # mechanism; they were not independently verified for this dataset.
        samsvae_dir="samsvae_gse146194_ping/seed{seed}",
        scouter_dir="gse146194_scouter/seed{seed}",
        scouter_projected_dir="gse146194_scouter/seed{seed}/projected",
        ping_allpairs_dir="gse146194_all_singles/seed{seed}",
        # GEARS retrained under the all-pairs (zero-training-doubles) split
        # and projected into program space, as for Norman's
        # gears_allpairs_dir.
        gears_allpairs_dir="gse146194_gears_all_singles/seed{seed}/projected",
        out_csv="results/gse146194_combo_seen_stratified.csv",
        gears_style_out_csv=None,
    ),
}


def gears_subgroup_map(seed_dir: Path) -> dict[str, str]:
    with open(seed_dir / "gears_split_subgroup.pkl", "rb") as handle:
        sg = pickle.load(handle)
    out: dict[str, str] = {}
    for name, conditions in sg["test_subgroup"].items():
        for condition in conditions:
            out[str(condition)] = name
    return out


def both_train_singles_conditions(ping_dir: Path) -> set[str]:
    """Double-gene conditions whose two constituent genes BOTH have a
    train-split single-gene condition, read from PING's own
    condition_summary.csv (which carries the shared split every method uses).

    This is the combo_seen2 task as the paper defines it ("both genes' own
    single effects disclosed in training, only the pairing withheld"). GEARS's
    own combo_seen2 label is broader: it also counts a gene whose single sits
    in the *validation* split as "seen". For those pairs PING's pair model
    has no train-split single to build on and does not score them, while
    run_norman_additive_baseline.py zero-fills the missing single (predicting
    one gene's effect alone) and GEARS scores them anyway -- so without this
    restriction each method would be averaged over a different condition set,
    which produces apparent between-method gaps that vanish on identical
    conditions. Every method's combo_seen2 score is restricted to this set so
    the stratum is genuinely common.
    """
    cs = pd.read_csv(ping_dir / "condition_summary.csv")
    train_single_genes = set(
        cs.loc[(cs["split"] == "train") & (cs["n_perturbed_genes"] == 1), "gene_a"].astype(str)
    )
    doubles = cs.loc[cs["n_perturbed_genes"] == 2]
    return {
        str(row.condition)
        for row in doubles.itertuples()
        if str(row.gene_a) in train_single_genes and str(row.gene_b) in train_single_genes
    }


def score_group(observed: pd.DataFrame, predicted: pd.DataFrame, conditions: list[str], rng: np.random.Generator) -> dict[str, float | int] | None:
    conditions = [c for c in conditions if c in observed.index and c in predicted.index]
    if not conditions:
        return None
    obs = observed.loc[conditions].to_numpy(dtype=float)
    pred = predicted.loc[conditions].reindex(columns=observed.columns).to_numpy(dtype=float)
    metrics = metrics_frame(conditions, obs, pred)
    return summarize_metric_table(metrics, obs, pred, n_bootstrap=1000, n_permutations=10000, rng=rng)


def score_group_strong_weak(
    observed: pd.DataFrame, predicted: pd.DataFrame, conditions: list[str], rng: np.random.Generator
) -> tuple[dict[str, float | int] | None, dict[str, float | int] | None]:
    """Median-split `conditions` by observed response norm into strong-/
    weak-effect halves (ping.metrics.strong_effect_mask), then score each
    half via score_group. It lives here rather than in paper_figures.py
    because a method's own prediction_metrics_by_condition.csv doesn't carry
    the canonical gears_subgroup label for methods with their own
    independent split, e.g. scFoundation-GEARS (see the module docstring)."""
    conditions = [c for c in conditions if c in observed.index]
    if not conditions:
        return None, None
    norms = observed.loc[conditions].apply(lambda row: float(np.linalg.norm(row.to_numpy(dtype=float))), axis=1)
    is_strong = pd.Series(strong_effect_mask(norms.to_numpy()), index=norms.index)
    strong = sorted(c for c in conditions if is_strong[c])
    weak = sorted(c for c in conditions if not is_strong[c])
    return score_group(observed, predicted, strong, rng), score_group(observed, predicted, weak, rng)


def _gears_style_partially_seen_row(seed: int, model_label: str, df: pd.DataFrame) -> dict[str, float | int] | None:
    """Mean GEARS-native MSE/Top-20-DE-MSE/Pearson/Top-20-DE-Pearson over a
    method's own combo_seen2 (both constituent genes' single-KOs seen in
    training, only the specific pairing withheld) conditions, matching
    Supplemental Table S3's own caption definition of "partially-seen-gene"
    and the combo_seen2-only convention used everywhere else in the paper
    for this exact task (Results Section "Genetic: Combinations of
    Partially Seen Genes"; Table S9's all-singles comparison). combo_seen1
    (only ONE gene's single-KO seen) is not included."""
    sub = df[df["gears_subgroup"].isin(GROUPS["combo_seen2"])]
    if sub.empty:
        return None
    # Top-20-DE columns are absent for a program-space response (e.g. PING):
    # there is no "top-20 differentially-expressed program" concept, so
    # run_gears_norman_ping.py never populates them for that response space.
    # NaN rather than KeyError for those two fields when that's the case.
    return {
        "seed": seed,
        "model": model_label,
        "n_conditions": int(len(sub)),
        "mse": float(sub["mse"].mean()),
        "mse_top20_de": float(sub["mse_top20_de"].mean()) if "mse_top20_de" in sub.columns else float("nan"),
        "pearson": float(sub["pearson"].mean()),
        "pearson_top20_de": float(sub["pearson_top20_de"].mean()) if "pearson_top20_de" in sub.columns else float("nan"),
    }


def compute_gears_style_partially_seen(root: Path, cfg: dict, seeds: tuple[int, ...]) -> pd.DataFrame:
    """PING/GEARS/scGen GEARS-native metric suite (MSE, Top-20 DE MSE,
    Pearson, Top-20 DE Pearson), restricted to combo_seen2 conditions, for
    Supplemental Tables S3/S7. Not computed for CIPHER (it has no
    GEARS-native columns). Norman-only; skipped for gse146194.

    PING's row uses PING_ALLPAIRS_MODEL, the model behind PING's cosine/RRMSE
    numbers on this stratum, not PING_MODEL, which is for the unseen-gene
    strata (combo_seen0/1/unseen_single)."""
    rows = []
    for seed in seeds:
        ping_dir = root / cfg["ping_dir"].format(seed=seed)
        ping_df = pd.read_csv(ping_dir / "gears_style_expression_metrics_by_condition.csv")
        ping_df = ping_df[(ping_df["model"] == PING_ALLPAIRS_MODEL) & (ping_df["target"] == PING_TARGET)]
        row = _gears_style_partially_seen_row(seed, "ping", ping_df)
        if row is not None:
            rows.append(row)

        gears_dir = root / cfg["gears_dir"].format(seed=seed)
        gears_metrics_path = gears_dir / "gears_compute_metrics_by_condition.csv"
        if gears_metrics_path.exists():
            gears_df = pd.read_csv(gears_metrics_path)
            gears_df = gears_df.rename(columns={"Unnamed: 0": "condition", "mse_de": "mse_top20_de", "pearson_de": "pearson_top20_de"})
            gears_df["gears_subgroup"] = gears_df["condition"].map(gears_subgroup_map(gears_dir))
            row = _gears_style_partially_seen_row(seed, "gears", gears_df)
            if row is not None:
                rows.append(row)

        scgen_dir = root / cfg["scgen_geneinput_dir"].format(seed=seed)
        scgen_df = pd.read_csv(scgen_dir / "gears_style_expression_metrics_by_condition.csv")
        scgen_df = scgen_df[scgen_df["split"] == "test"]
        row = _gears_style_partially_seen_row(seed, "scgen", scgen_df)
        if row is not None:
            rows.append(row)

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="norman")
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--out-csv", default=None, help="Defaults to the dataset's own results/{dataset}_combo_seen_stratified.csv")
    parser.add_argument("--gears-style-out-csv", default=None, help="Norman only; ignored for gse146194")
    parser.add_argument(
        "--seeds", default=None,
        help="Comma-separated override of the dataset's default seed list.",
    )
    args = parser.parse_args()
    cfg = DATASETS[args.dataset]
    root = Path(args.results_root)
    out_csv = args.out_csv or cfg["out_csv"]
    gears_style_out_csv = args.gears_style_out_csv or cfg["gears_style_out_csv"]
    seeds = tuple(int(s) for s in args.seeds.split(",")) if args.seeds else cfg["seeds"]

    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)

        ping_dir = root / cfg["ping_dir"].format(seed=seed)
        ping_obs = pd.read_csv(ping_dir / f"observed_response_{PING_TARGET}_{PING_MODEL}.csv", index_col=0)
        seen2_eligible = both_train_singles_conditions(ping_dir)
        ping_pred = pd.read_csv(ping_dir / f"predicted_response_{PING_TARGET}_{PING_MODEL}.csv", index_col=0)
        # combo_seen2 model (see PING_ALLPAIRS_MODEL above); its observed rows are a subset of ping_obs's.
        ping_allpairs_pred = pd.read_csv(
            ping_dir / f"predicted_response_{PING_TARGET}_{PING_ALLPAIRS_MODEL}.csv", index_col=0)

        # Additive baseline (run_norman_additive_baseline.py's own output,
        # not a PING model -- generic dataset-level dir, optional the same
        # way scFoundation-GEARS is, since not every dataset config sets
        # additive_dir).
        additive_dir_name = cfg.get("additive_dir")
        additive_obs = None
        additive_pred = None
        if additive_dir_name is not None:
            additive_dir = root / additive_dir_name.format(seed=seed)
            additive_obs_path = additive_dir / "observed_response.csv"
            if additive_obs_path.exists():
                additive_obs = pd.read_csv(additive_obs_path, index_col=0)
                additive_pred = pd.read_csv(additive_dir / "predicted_response.csv", index_col=0)

        # PING/GEARS all-pairs (zero double-gene training conditions, every
        # available single disclosed -- Results, "Genetic: All-Pairs
        # Setting"): a genuinely separate refit from the standard-split
        # ping_obs/gears_obs loaded above, read only for the all_pairs_pool
        # group below. run_norman_ping_all_singles.py writes PING (EB) ("ping_eb_allpairs": naive_sum, eb target) and
        # PING (Moment) ("ping_moment_allpairs": naive_sum_scaled, raw target); GEARS all-pairs is its own retrain.
        ping_allpairs_dir_name = cfg.get("ping_allpairs_dir")
        ping_allpairs = {}
        if ping_allpairs_dir_name is not None:
            pa_dir = root / ping_allpairs_dir_name.format(seed=seed)
            for label, model, target in (
                ("ping_moment_allpairs", "naive_sum_scaled", "raw"),
                ("ping_eb_allpairs", "naive_sum", "eb"),
            ):
                obs_path = pa_dir / f"observed_response_{target}_{model}.csv"
                pred_path = pa_dir / f"predicted_response_{target}_{model}.csv"
                if obs_path.exists() and pred_path.exists():
                    ping_allpairs[label] = (
                        pd.read_csv(obs_path, index_col=0), pd.read_csv(pred_path, index_col=0)
                    )

        gears_allpairs = {}
        gears_allpairs_dir_name = cfg.get("gears_allpairs_dir")
        if gears_allpairs_dir_name is not None:
            ga_dir = root / gears_allpairs_dir_name.format(seed=seed)
            obs_path = ga_dir / "observed_response.csv"
            if obs_path.exists():
                gears_allpairs["gears_allpairs"] = (
                    pd.read_csv(obs_path, index_col=0), pd.read_csv(ga_dir / "predicted_response.csv", index_col=0)
                )

        # SAMS-VAE (see samsvae_dir comment in DATASETS above): architecturally
        # has NO mechanism for withholding a gene's own single-KO profile --
        # ALL single-guide cells go to train/val unconditionally regardless of
        # the injected canonical split (NormanOODCombinationDataModule's
        # _get_split_labels) -- so it occupies exactly CIPHER/scGen's
        # fairness category (unconditional single-KO access), fairly
        # comparable only on combo_seen2, never combo_seen0/1 or
        # unseen_single. Its run script (run_samsvae_norman_ping.py) only
        # scores combo_seen2 conditions in the first place. Optional per
        # dataset.
        samsvae_obs = None
        samsvae_pred = None
        samsvae_dir_name = cfg.get("samsvae_dir")
        if samsvae_dir_name is not None:
            samsvae_dir = root / samsvae_dir_name.format(seed=seed)
            samsvae_obs_path = samsvae_dir / "observed_response.csv"
            if samsvae_obs_path.exists():
                samsvae_obs = pd.read_csv(samsvae_obs_path, index_col=0)
                samsvae_pred = pd.read_csv(samsvae_dir / "predicted_response.csv", index_col=0)
            else:
                print(f"  seed {seed}: SAMS-VAE response not available yet, skipping for this seed")

        # GEARS's split/subgroup labels (gears_split_subgroup.pkl) are written
        # right after the train/test split is built, well before training
        # finishes -- they define which conditions fall into each
        # combo_seen*/unseen_single group and are needed regardless of
        # whether GEARS's own predictions exist. GEARS's
        # observed/predicted_response.csv, by contrast, need a fully trained
        # model. Load these independently so every OTHER method can still be
        # scored against the group membership when GEARS's responses are
        # missing for a seed, as for scFoundation-GEARS below.
        gears_dir = root / cfg["gears_dir"].format(seed=seed)
        gears_subgroup = gears_subgroup_map(gears_dir)
        # Response VALUES come from the projected directory when the dataset
        # config has one (see gears_projected_dir's comment above);
        # gears_dir itself stays pointed at the raw directory regardless,
        # since gears_subgroup_map above needs its gears_split_subgroup.pkl.
        gears_response_dir = root / cfg.get("gears_projected_dir", cfg["gears_dir"]).format(seed=seed)
        gears_obs_path = gears_response_dir / "observed_response.csv"
        if gears_obs_path.exists():
            gears_obs = pd.read_csv(gears_obs_path, index_col=0)
            gears_pred = pd.read_csv(gears_response_dir / "predicted_response.csv", index_col=0)
        else:
            print(f"  seed {seed}: GEARS response not available, "
                  f"scoring every other method against the real split/subgroup labels anyway")
            gears_obs = None
            gears_pred = None

        cipher_dir = root / cfg["cipher_pflog_dir"].format(seed=seed)
        cipher_obs = pd.read_csv(cipher_dir / "observed_response.csv", index_col=0)
        cipher_pred = pd.read_csv(cipher_dir / "predicted_response.csv", index_col=0)

        cipher_raw_dir = root / cfg["cipher_raw_dir"].format(seed=seed)
        cipher_raw_obs = pd.read_csv(cipher_raw_dir / "observed_response.csv", index_col=0)
        cipher_raw_pred = pd.read_csv(cipher_raw_dir / "predicted_response.csv", index_col=0)

        scgen_dir = root / cfg["scgen_dir"].format(seed=seed)
        scgen_obs = pd.read_csv(scgen_dir / "observed_response.csv", index_col=0)
        scgen_pred = pd.read_csv(scgen_dir / "predicted_response.csv", index_col=0)

        # scFoundation-GEARS (Norman only -- see module docstring) runs on its
        # own gene panel with its own split: scored in its own space,
        # matched with the other methods only by condition name via the
        # intersections below, not folded into `five_way_common` (which
        # would shrink the shared set for the other methods). Its condition
        # set is only its held-out test conditions, so it gets scored on
        # whatever of GEARS's labeled conditions fall in that test set. A
        # seed without results is skipped.
        #
        # Reads observed_response.csv/predicted_response.csv (the
        # control-relative response, from the evaluate_gears_ping_metrics.py
        # conversion step), NOT observed/predicted_mean_expression.csv
        # (written by run_scfoundation_gears_norman_local.py's
        # save_condition_means): raw per-condition mean expression is
        # dominated by a shared, perturbation-independent baseline
        # cell-state signature, so cosine similarity on it is near 1 for any
        # method.
        scfoundation_obs = None
        scfoundation_pred = None
        if cfg["scfoundation_dir"] is not None:
            scfoundation_dir = root / cfg["scfoundation_dir"].format(seed=seed)
            scfoundation_obs_path = scfoundation_dir / "observed_response.csv"
            if scfoundation_obs_path.exists():
                scfoundation_obs = pd.read_csv(scfoundation_obs_path, index_col=0)
                scfoundation_pred = pd.read_csv(scfoundation_dir / "predicted_response.csv", index_col=0)
            else:
                print(f"  seed {seed}: scFoundation-GEARS response not available yet, skipping for this seed")

        # Scouter (see scouter_dir comment in DATASETS above): unlike
        # scFoundation-GEARS, uses the SAME canonical split/gene panel as
        # everyone else (the dataset's h5ad, gears_split_conditions.csv) --
        # its condition pool is only smaller because setup_ad() drops
        # conditions whose perturbed gene(s) lack a gene-embedding entry
        # entirely (a handful of genes, typically <2% of conditions). Scored
        # the same way as scFoundation-GEARS (own pool, matched by condition
        # name, across all four groups independently) since it isn't an
        # exact subset of the other methods' pool either.
        scouter_obs = None
        scouter_pred = None
        if cfg.get("scouter_dir") is not None:
            # Response VALUES from the projected directory when the dataset
            # config has one (see scouter_projected_dir's comment above);
            # condition-name matching against gears_subgroup is unaffected
            # either way.
            scouter_dir = root / cfg.get("scouter_projected_dir", cfg["scouter_dir"]).format(seed=seed)
            scouter_obs_path = scouter_dir / "observed_response.csv"
            if scouter_obs_path.exists():
                scouter_obs = pd.read_csv(scouter_obs_path, index_col=0)
                scouter_pred = pd.read_csv(scouter_dir / "predicted_response.csv", index_col=0)
            else:
                print(f"  seed {seed}: Scouter response not available yet, skipping for this seed")

        # AttentionPert (Norman only -- see attentionpert_dir comment in
        # DATASETS above): real canonical GEARS split (verified 234/234), own
        # 5,025-gene HVG panel. Same own-pool / all-four-groups / matched-by-
        # condition-name treatment as scFoundation-GEARS and Scouter.
        attentionpert_obs = None
        attentionpert_pred = None
        if cfg.get("attentionpert_dir") is not None:
            attentionpert_dir = root / cfg["attentionpert_dir"].format(seed=seed)
            attentionpert_obs_path = attentionpert_dir / "observed_response.csv"
            if attentionpert_obs_path.exists():
                attentionpert_obs = pd.read_csv(attentionpert_obs_path, index_col=0)
                attentionpert_pred = pd.read_csv(attentionpert_dir / "predicted_response.csv", index_col=0)
            else:
                print(f"  seed {seed}: AttentionPert response not available yet, skipping for this seed")

        # combo_seen2 (both constituent genes seen in OTHER training pairs --
        # the genetic analogue of drug LOCO, Section~sec:norman-combo-seen12):
        # all five methods have real single-gene information for both genes
        # (PING/GEARS via the training split, CIPHER/scGen unconditionally),
        # so a common-to-all-five comparison is apples to apples.
        #
        # combo_seen0 and combo_seen1 (Sections~sec:two-new-combo-gene /
        # sec:one-new-combo-gene) BOTH have at least one ood_gene (GEARS's
        # DataSplitter(split_type="simulation") holds out a whole gene's
        # single-KO from training, not just its pairings). CIPHER/scGen are
        # calibrated from every available single-KO profile regardless of
        # split, so for that ood gene they have the true single-gene effect
        # while PING/GEARS have none -- not a mild dilution but the entire
        # content of the comparison for that gene. combo_seen1's single
        # unseen gene has exactly the same missing-single-KO structure as
        # combo_seen0's two, so both are scored without CIPHER/scGen,
        # matching the paper's separate "Single Unknown" vs "Both Unknown"
        # sections.
        # "ping" here is PING_ALLPAIRS_MODEL (pair_model) -- combo_seen2 is the only stratum five_way_methods scores
        # (see the seen2_conditions loop below).
        five_way_methods = {
            "ping": (ping_obs, ping_allpairs_pred),
            "cipher_pflog": (cipher_obs, cipher_pred),
            "cipher_raw": (cipher_raw_obs, cipher_raw_pred),
            "scgen": (scgen_obs, scgen_pred),
        }
        # Additive baseline scored on combo_seen2 only -- it's a train-singles-only
        # additive sum (additive_train_singles), so combo_seen2 (both genes' singles seen in
        # training) is the stratum where it's guaranteed genuinely
        # comparable; not verified here whether its own coverage extends
        # further.
        if additive_obs is not None:
            five_way_methods["additive"] = (additive_obs, additive_pred)
        # SAMS-VAE: same "add to the dict, don't fold into five_way_common"
        # treatment as additive above -- its own combo_seen2
        # condition set (restricted further by its HVG gene panel and design-
        # gene coverage) is smaller than and not necessarily a subset of the
        # other methods' shared common set, and folding it in would shrink
        # every other method's n. score_group's own
        # `c in observed.index` filter naturally restricts scoring to
        # whatever of seen2_conditions SAMS-VAE actually has.
        if samsvae_obs is not None:
            five_way_methods["samsvae"] = (samsvae_obs, samsvae_pred)
        five_way_common = (
            set(ping_obs.index) & set(cipher_obs.index)
            & set(cipher_raw_obs.index) & set(scgen_obs.index)
        )
        if gears_obs is not None:
            five_way_methods["gears"] = (gears_obs, gears_pred)
            five_way_common &= set(gears_obs.index)
            ping_gears_common = set(ping_obs.index) & set(gears_obs.index)
        else:
            # No GEARS response for this seed: fall back to PING alone for
            # the PING/GEARS strata below rather than contributing no rows
            # at all.
            ping_gears_common = set(ping_obs.index)
        ping_gears_methods = [("ping", (ping_obs, ping_pred))] + (
            [("gears", (gears_obs, gears_pred))] if gears_obs is not None else []
        )
        # The unseen-gene strata (combo_seen0, combo_seen1, unseen_single and
        # its strong/weak halves) are scored on ONE condition set shared by
        # PING, GEARS, Scouter and AttentionPert. Scouter/AttentionPert each
        # have their own coverage (a gene with no embedding drops a
        # condition), so without the intersection a method could be averaged
        # over a slightly different set than the methods it is compared
        # with. scFoundation-GEARS is deliberately NOT folded in: it runs on
        # its own split and gene panel, so including it could shrink every
        # other method's set; it is scored on whatever part of the common
        # set it covers, as for combo_seen2.
        unseen_common = set(ping_gears_common)
        for _extra_obs in (scouter_obs, attentionpert_obs):
            if _extra_obs is not None:
                unseen_common &= set(_extra_obs.index)
        # One strong/weak split for every method, taken at the median
        # observed-response norm of PING's own (raw) observed response over
        # the common unseen_single set -- not re-derived per method from each
        # method's own observed file, which can order conditions differently
        # for the natively-scored methods.
        _us = sorted({c for c, s in gears_subgroup.items() if s in GROUPS["unseen_single"]} & unseen_common)
        if _us:
            _norms = ping_obs.loc[_us].apply(lambda row: float(np.linalg.norm(row.to_numpy(dtype=float))), axis=1)
            _is_strong = pd.Series(strong_effect_mask(_norms.to_numpy()), index=_norms.index)
            unseen_strong = {c for c in _us if _is_strong[c]}
            unseen_weak = {c for c in _us if not _is_strong[c]}
        else:
            unseen_strong, unseen_weak = set(), set()
        seen2_conditions = (
            {c for c, s in gears_subgroup.items() if s in GROUPS["combo_seen2"]}
            & five_way_common & seen2_eligible
        )
        n_label = sum(1 for s in gears_subgroup.values() if s in GROUPS["combo_seen2"])
        print(f"  seed {seed}: combo_seen2 scored on {len(seen2_conditions)} of {n_label} GEARS-labelled pairs "
              f"(both genes have a train-split single, and every common-set method covers the pair)")
        for model_label, (obs, pred) in five_way_methods.items():
            summary = score_group(obs, pred, sorted(seen2_conditions), rng)
            if summary is not None:
                rows.append({"seed": seed, "model": model_label, "group": "combo_seen2", **summary})

        seen1_conditions = {c for c, s in gears_subgroup.items() if s in GROUPS["combo_seen1"]} & unseen_common
        for model_label, (obs, pred) in ping_gears_methods:
            summary = score_group(obs, pred, sorted(seen1_conditions), rng)
            if summary is not None:
                rows.append({"seed": seed, "model": model_label, "group": "combo_seen1", **summary})

        if scfoundation_obs is not None:
            # scFoundation-GEARS runs on its own dataset/split (not subject
            # to the CIPHER/scGen unconditional-single-KO fairness concern
            # above, since it has a genuine train/test split of its own) --
            # score it separately in every group its own test set covers,
            # matched by condition name only (not folded into the
            # cross-method common-condition sets above).
            for group_name in ("combo_seen0", "combo_seen1", "combo_seen2", "unseen_single", "loco_pool"):
                scfoundation_group_conditions = {
                    c for c, s in gears_subgroup.items() if s in GROUPS[group_name]
                } & set(scfoundation_obs.index)
                if group_name == "combo_seen2":
                    # the identical pair set every common-set method is scored on
                    scfoundation_group_conditions &= seen2_conditions
                elif group_name in ("combo_seen0", "combo_seen1", "unseen_single"):
                    scfoundation_group_conditions &= unseen_common
                scfoundation_summary = score_group(
                    scfoundation_obs, scfoundation_pred, sorted(scfoundation_group_conditions), rng
                )
                if scfoundation_summary is not None:
                    rows.append({"seed": seed, "model": "scfoundation_gears", "group": group_name, **scfoundation_summary})
                if group_name == "unseen_single":
                    strong_summary = score_group(scfoundation_obs, scfoundation_pred, sorted(unseen_strong), rng)
                    weak_summary = score_group(scfoundation_obs, scfoundation_pred, sorted(unseen_weak), rng)
                    if strong_summary is not None:
                        rows.append({"seed": seed, "model": "scfoundation_gears", "group": "unseen_single_strong", **strong_summary})
                    if weak_summary is not None:
                        rows.append({"seed": seed, "model": "scfoundation_gears", "group": "unseen_single_weak", **weak_summary})

        if scouter_obs is not None:
            # Scouter uses the real canonical split (same information regime
            # as PING/GEARS/scFoundation-GEARS, not CIPHER/scGen/SAMS-VAE's
            # unconditional-access restriction) -- score across all four
            # groups, matched by condition name only against its own
            # (embedding-coverage-restricted) pool, same pattern as
            # scFoundation-GEARS immediately above.
            for group_name in ("combo_seen0", "combo_seen1", "combo_seen2", "unseen_single", "loco_pool"):
                scouter_group_conditions = {
                    c for c, s in gears_subgroup.items() if s in GROUPS[group_name]
                } & set(scouter_obs.index)
                if group_name == "combo_seen2":
                    # the identical pair set every common-set method is scored on
                    scouter_group_conditions &= seen2_conditions
                elif group_name in ("combo_seen0", "combo_seen1", "unseen_single"):
                    scouter_group_conditions &= unseen_common
                scouter_summary = score_group(
                    scouter_obs, scouter_pred, sorted(scouter_group_conditions), rng
                )
                if scouter_summary is not None:
                    rows.append({"seed": seed, "model": "scouter", "group": group_name, **scouter_summary})
                if group_name == "unseen_single":
                    strong_summary = score_group(scouter_obs, scouter_pred, sorted(unseen_strong), rng)
                    weak_summary = score_group(scouter_obs, scouter_pred, sorted(unseen_weak), rng)
                    if strong_summary is not None:
                        rows.append({"seed": seed, "model": "scouter", "group": "unseen_single_strong", **strong_summary})
                    if weak_summary is not None:
                        rows.append({"seed": seed, "model": "scouter", "group": "unseen_single_weak", **weak_summary})

        if attentionpert_obs is not None:
            # Same rationale as the Scouter / scFoundation-GEARS blocks above:
            # real canonical split, own (HVG-restricted) condition/gene pool,
            # scored across all four groups matched by condition name only.
            for group_name in ("combo_seen0", "combo_seen1", "combo_seen2", "unseen_single", "loco_pool"):
                attentionpert_group_conditions = {
                    c for c, s in gears_subgroup.items() if s in GROUPS[group_name]
                } & set(attentionpert_obs.index)
                if group_name == "combo_seen2":
                    # the identical pair set every common-set method is scored on
                    attentionpert_group_conditions &= seen2_conditions
                elif group_name in ("combo_seen0", "combo_seen1", "unseen_single"):
                    attentionpert_group_conditions &= unseen_common
                attentionpert_summary = score_group(
                    attentionpert_obs, attentionpert_pred, sorted(attentionpert_group_conditions), rng
                )
                if attentionpert_summary is not None:
                    rows.append({"seed": seed, "model": "attentionpert", "group": group_name, **attentionpert_summary})
                if group_name == "unseen_single":
                    strong_summary = score_group(attentionpert_obs, attentionpert_pred, sorted(unseen_strong), rng)
                    weak_summary = score_group(attentionpert_obs, attentionpert_pred, sorted(unseen_weak), rng)
                    if strong_summary is not None:
                        rows.append({"seed": seed, "model": "attentionpert", "group": "unseen_single_strong", **strong_summary})
                    if weak_summary is not None:
                        rows.append({"seed": seed, "model": "attentionpert", "group": "unseen_single_weak", **weak_summary})

        # combo_seen0 (both-unknown): empty by construction for gse146194 at
        # every one of its three chosen seeds (module docstring) --
        # score_group returns None for an empty condition list, so this
        # simply contributes no rows for that dataset, not an error.
        seen0_conditions = {c for c, s in gears_subgroup.items() if s in GROUPS["combo_seen0"]} & unseen_common
        for model_label, (obs, pred) in ping_gears_methods:
            summary = score_group(obs, pred, sorted(seen0_conditions), rng)
            if summary is not None:
                rows.append({"seed": seed, "model": model_label, "group": "combo_seen0", **summary})

        unseen_single_conditions = (
            {c for c, s in gears_subgroup.items() if s in GROUPS["unseen_single"]} & unseen_common
        )
        for model_label, (obs, pred) in ping_gears_methods:
            summary = score_group(obs, pred, sorted(unseen_single_conditions), rng)
            if summary is not None:
                rows.append({"seed": seed, "model": model_label, "group": "unseen_single", **summary})
            strong_summary = score_group(obs, pred, sorted(unseen_strong), rng)
            weak_summary = score_group(obs, pred, sorted(unseen_weak), rng)
            if strong_summary is not None:
                rows.append({"seed": seed, "model": model_label, "group": "unseen_single_strong", **strong_summary})
            if weak_summary is not None:
                rows.append({"seed": seed, "model": model_label, "group": "unseen_single_weak", **weak_summary})

        # loco_pool (Results, "Genetic: Combinations of Partially Seen
        # Genes"): the full standard-split held-out test-double pool
        # (combo_seen0+1+2 pooled), scored with the same PING/GEARS method
        # set and PING_MODEL as the combo_seen0/combo_seen1 blocks
        # above -- these are the "some real doubles in training" methods,
        # matching this pool's own information regime. Not five_way_methods
        # (CIPHER/scGen belong to all_pairs_pool below instead; samsvae
        # remains combo_seen2-only).
        loco_pool_conditions = (
            {c for c, s in gears_subgroup.items() if s in GROUPS["loco_pool"]} & ping_gears_common
        )
        for model_label, (obs, pred) in ping_gears_methods:
            summary = score_group(obs, pred, sorted(loco_pool_conditions), rng)
            if summary is not None:
                rows.append({"seed": seed, "model": model_label, "group": "loco_pool", **summary})

        # all_pairs_pool (Results, "Genetic: All-Pairs Setting"): the same
        # pooled test-double set as loco_pool, but for the zero-training-
        # double methods -- CIPHER/scGen (always-unconditional single-gene
        # calibration, no refit needed) and PING/GEARS's own all-pairs
        # refits (zero double-gene training conditions, every single
        # disclosed). Each method's own obs/pred index restricts coverage
        # naturally (score_group's own `c in observed.index` filter), same
        # "own pool, matched by condition name" pattern as scFoundation-
        # GEARS/Scouter/AttentionPert above -- not folded into
        # ping_gears_common, since these methods' natural coverage isn't
        # bounded by the standard split's train/test partition at all.
        all_pairs_pool_conditions = {c for c, s in gears_subgroup.items() if s in GROUPS["all_pairs_pool"]}
        all_pairs_methods = {
            "cipher_pflog": (cipher_obs, cipher_pred),
            "cipher_raw": (cipher_raw_obs, cipher_raw_pred),
            "scgen": (scgen_obs, scgen_pred),
            **ping_allpairs,
            **gears_allpairs,
        }
        for model_label, (obs, pred) in all_pairs_methods.items():
            group_conditions = all_pairs_pool_conditions & set(obs.index)
            summary = score_group(obs, pred, sorted(group_conditions), rng)
            if summary is not None:
                rows.append({"seed": seed, "model": model_label, "group": "all_pairs_pool", **summary})

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"Wrote {len(df)} rows -> {out_csv}")

    agg = (
        df.groupby(["model", "group"])[["n_conditions", "mean_cosine", "mean_relative_residual_norm", "global_r2"]]
        .agg(["mean", "std"])
    )
    print(agg)

    if gears_style_out_csv is not None:
        gears_style_df = compute_gears_style_partially_seen(root, cfg, seeds)
        gears_style_df.to_csv(gears_style_out_csv, index=False)
        print(f"Wrote {len(gears_style_df)} rows -> {gears_style_out_csv}")
        gears_style_agg = (
            gears_style_df.groupby("model")[["n_conditions", "mse", "mse_top20_de", "pearson", "pearson_top20_de"]]
            .agg(["mean", "std"])
        )
        print(gears_style_agg)


if __name__ == "__main__":
    main()
