"""Plotting and loading code behind the paper's benchmark figures.

The notebooks in ``notebooks/`` build every figure from finished result directories: each one loads a task's
per-method summaries with the loaders here, shows them as a table, and passes them to ``build_figure`` (or one of
the task-specific drawing functions). This module holds what those notebooks share: the figure style, the method
lists and result-directory patterns of each task, the loaders, and the panel-drawing functions.

``build_figure`` draws the standard layout: (A) mean cosine against RRMSE per method, (B) wall-clock time,
(C, D) observed and predicted responses for one held-out condition, per method.
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path
from typing import Optional

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from panel_labels import label_axes

# Canonical cosine/RRMSE/R^2 implementations (ping.metrics) -- used by
# load_additive_all_singles_summary, which computes its metrics from the
# observed/predicted response matrices itself (see that function's
# docstring). Everything else in this module reads pre-computed metrics
# straight from CSVs.
from ping.metrics import cosine, global_r2, pooled_rrmse, relative_residual_norm, strong_effect_mask  # noqa: F401


def rrmse_over_seeds(df: pd.DataFrame, seed_col: str = "seed") -> float:
    """RRMSE of each seed's conditions (``pooled_rrmse``), averaged over seeds: how every multi-seed RRMSE in the
    paper is combined. ``df`` holds one row per seed and condition."""
    return float(np.mean([pooled_rrmse(g["observed_norm"], g["residual_norm"]) for _, g in df.groupby(seed_col)]))


def in_notebook() -> bool:
    """True inside a Jupyter kernel (figures are then also shown under the cell that draws them)."""
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    shell = get_ipython()
    return shell is not None and shell.__class__.__name__ == "ZMQInteractiveShell"


MAIN_CASE_TITLE_SIZE = 7  # the case-study titles of a main figure's narrow panels (supplemental panels use 8)


def main_figure_axes():
    """The four panels of a main benchmark figure, one row at the page's text width: overview, timing, and two
    case studies. Drawn at its printed size, so font sizes are the printed ones. The unused columns are gaps; the
    one after the timing panel holds its method labels, which also serve as the colour key of the overview."""
    fig = plt.figure(figsize=(7.4, 2.2), facecolor="white")
    gs = GridSpec(1, 7, figure=fig, width_ratios=[1.22, 0.34, 0.62, 1.32, 1.0, 0.3, 1.0],
                  wspace=0.0, left=0.065, right=0.995, top=0.83, bottom=0.2)
    return fig, tuple(fig.add_subplot(gs[0, k]) for k in (0, 2, 4, 6))


def finish_main_timing_panel(ax) -> None:
    """Title, a short axis label and legible ticks for the narrow timing panel of a main figure: one per decade,
    or one per two decades when the times span more than three."""
    from matplotlib.ticker import LogLocator
    ax.set_title("Wall-clock time", fontsize=8)
    ax.set_xlabel("Seconds", fontsize=8)
    low, high = ax.get_xlim()
    decades = np.log10(high / low)
    ax.xaxis.set_major_locator(LogLocator(base=100 if decades > 3 else 10, subs=(1.0,), numticks=12))


def save_figure(fig, out_path) -> None:
    """Write ``fig`` to ``out_path`` and close it; in a notebook, show it first."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    if in_notebook():
        from IPython.display import display

        display(fig)
    plt.close(fig)
    print(f"Saved {out_path.name}")


def format_seconds(x) -> str:
    if x is None or pd.isna(x):
        return ""
    return f"{x:.1f}s" if x < 60 else f"{x / 60:.1f}m" if x < 3600 else f"{x / 3600:.1f}h"


def summary_table(summaries: dict, timings: Optional[dict] = None) -> pd.DataFrame:
    """The numbers a benchmark figure plots, one row per method: mean cosine, RRMSE, RMSE, conditions scored and
    wall-clock time (the columns a loader did not return are left out)."""
    rows = []
    for label, s in summaries.items():
        rows.append({"method": label, "mean_cosine": s.get("mean_cosine"), "rrmse": s.get("rrmse"),
                     "rmse": s.get("mean_rmse", s.get("rmse")), "global_r2": s.get("global_r2"),
                     "n_conditions": s.get("n_conditions"),
                     "wall_clock": format_seconds((timings or {}).get(label))})
    table = pd.DataFrame(rows).set_index("method")
    return table.dropna(axis=1, how="all").round(3)

# ---------------------------------------------------------------------------
# Global figure style — font + neutral aesthetics, applied to every figure
# this module builds so nothing falls back to matplotlib's stock look.
# ---------------------------------------------------------------------------

INK           = "#242424"   # primary text / ink
AXIS_GREY     = "#595959"   # spines, tick marks, reference rules
GRID_GREY     = "#DBD7CF"   # warm light gridlines
ZERO_LINE     = "#C9C3B8"   # dashed y=0 baselines
IDENTITY_LINE = "#B3ACA0"   # y=x identity line in obs-vs-pred panels
MUTED_INK     = "#8A857C"   # de-emphasised captions ("higher is better", …)
NODATA_GREY   = "#B3AFA8"   # "no data" placeholders
FALLBACK_COLOR = "#7C7770"  # a method with no registered colour

# Arial first, with metric-compatible / near-identical fallbacks so figures
# render the same on machines without Arial proper.
STYLE = {
    "font.family":      "sans-serif",
    "font.sans-serif":  ["Arial", "Liberation Sans", "Helvetica Neue",
                         "Helvetica", "DejaVu Sans"],
    "pdf.fonttype":     42,   # embed TrueType — selectable/editable text in the PDF
    "ps.fonttype":      42,
    "text.color":       INK,
    "axes.labelcolor":  INK,
    "axes.titlecolor":  INK,
    "axes.edgecolor":   AXIS_GREY,
    "axes.linewidth":   0.8,
    "xtick.color":      AXIS_GREY,
    "ytick.color":      AXIS_GREY,
    "xtick.labelcolor": INK,
    "ytick.labelcolor": INK,
    "grid.color":       GRID_GREY,
    "grid.linewidth":   0.6,
    "legend.frameon":   True,
    "legend.framealpha": 0.9,
    "legend.edgecolor": GRID_GREY,
    "legend.facecolor": "white",
    "figure.facecolor": "white",
    "axes.facecolor":   "white",
    "savefig.facecolor": "white",
}
for _k, _v in STYLE.items():
    try:
        matplotlib.rcParams[_k] = _v
    except (KeyError, ValueError):  # rcParam not present on this mpl version
        pass

# ---------------------------------------------------------------------------
# Color / label registry
# ---------------------------------------------------------------------------
# Method colours are grouped into semantic families (PING = warm red; the
# amortised-VAE methods = violet; optimal-transport methods = teal; the
# GEARS/graph methods = amber). Within a family the members are deliberately
# close and separated by the legend + a fixed sort order, not hue alone.

PING_RED     = "#C13A2B"   # PING (EB) — deep red
PING_SALMON  = "#E77C5A"   # PING (Moment) — light coral

VAE_COLORS = {
    "scGen":      "#4C3FB0",
    "scVIDR":     "#7A5EC8",
    "CPA":        "#A48BD6",
    "chemCPA":    "#BBA6DE",
    "PerturbNet": "#3C79A8",
}

TRANSPORT_COLORS = {
    "CellOT":   "#1E9C86",
    "CellFlow": "#68C2A6",
}

OTHER_COLORS = {
    "GEARS":              "#C49A0A",  # mustard: orange (#D9871F) read as PING (Moment)'s coral at panel-A alpha
    "scFoundation-GEARS": "#8F5A22",
    "CIPHER":             "#4E9C3C",
    "CIPHER (pflog)":     "#286F45",
    "D-SPIN":             "#4F6E92",
    "ARC/STATE":          "#20785A",
    "biolord":            "#8A4C9E",
    "SAMS-VAE":           "#C24E86",
    "Scouter":            "#2C86B0",
    "AttentionPert":      "#B07C4A",
    "Observed":           "#9AA0A6",
}

ADD_GRAY   = "#B4B0A8"

METHOD_COLORS: dict[str, str] = {
    # Bare "PING": used where a figure has only one PING model.
    "PING":                PING_RED,
    "PING (EB)":           PING_RED,
    "PING (Moment)":       PING_SALMON,
    **VAE_COLORS,
    **TRANSPORT_COLORS,
    **OTHER_COLORS,
    "Additive":                        ADD_GRAY,
    # Pairs from singles only (genetic): PING variants keep the PING reds, GEARS variants the GEARS orange. These are
    # exact-string lookups: renaming a method label needs a matching change here, or its dot falls back to grey.
    "PING (EB, all-pairs)":             PING_RED,
    "PING (Moment, all-pairs)":         PING_SALMON,
    "GEARS (all-pairs)":                OTHER_COLORS["GEARS"],
    "D-SPIN":                          OTHER_COLORS["D-SPIN"],
}

# ---------------------------------------------------------------------------
# Benchmark method registries
# ---------------------------------------------------------------------------

PBMC_ALLPAIRS_METHODS: list[tuple[str, str]] = [
    ("PING (Moment)",  "pbmc_ping_moment/seed{s}"),
    ("PING (EB)",      "pbmc_ping_eb/seed{s}"),
    # Baselines are trained in gene space and projected into PING's program space.
    ("scGen",          "pbmc_scgen_geneinput/seed{s}/projected"),
    ("scVIDR",         "pbmc_scvidr_geneinput/seed{s}/projected"),
    ("CPA",            "pbmc_cpa_geneinput/seed{s}/projected"),
    ("chemCPA",        "pbmc_chemcpa_geneinput/seed{s}/projected"),
    ("CellOT",         "pbmc_cellot_geneinput/seed{s}/projected"),
    ("CellFlow",       "pbmc_cellflow_geneinput/seed{s}/projected"),
    ("PerturbNet",     "pbmc_perturbnet_geneinput/seed{s}/projected"),
    ("biolord",        "pbmc_biolord_geneinput/seed{s}/projected"),
    # "Additive" reads the unscaled additive row of PING (Moment)'s own result directory (see
    # PBMC_ALLPAIRS_SUMMARY_OVERRIDES).
    ("Additive",       "pbmc_ping_moment/seed{s}"),
]

PBMC_ALLPAIRS_SUMMARY_OVERRIDES: dict[str, dict] = {
    # The additive baseline's per-condition metrics are in their own file; without by_condition_filename the pooled
    # RRMSE would be recomputed from PING (Moment)'s file.
    "Additive": {
        "model_filter": "observed_single_drug_additive_baseline",
        "by_condition_filename": "additive_metrics_by_condition.csv",
    },
}

# Case study for both all-pairs figures: a pair where PING (Moment) improves the additive sum's magnitude at the same
# cosine (moment scaling only rescales the sum).
PBMC_ALLPAIRS_CASE_STUDY = "Bortezomib (PS-341)_Dasatinib_CD3"

# The main figure curates the case-study panel down to PING (Moment); the
# supplemental keeps every method. Overall-accuracy and timing panels always
# show all methods.
PBMC_ALLPAIRS_MAIN_METHODS: list[tuple[str, str]] = [
    ("PING (Moment)", "pbmc_ping_moment/seed{s}"),
]

PBMC_LOCO_METHODS: list[tuple[str, str]] = [
    ("PING (EB)",         "pbmc_ping_pair_model"),
    ("CellFlow",   "pbmc_cellflow_loco_geneinput/seed{s}/projected_unifiedtruth"),
    ("PerturbNet", "pbmc_perturbnet_loco_geneinput/seed{s}/projected_unifiedtruth"),
    ("biolord",    "pbmc_biolord_loco_geneinput/seed{s}/projected_unifiedtruth"),
    # "Additive": the unscaled additive prediction saved by the same PING run (see PBMC_LOCO_SUMMARY_OVERRIDES).
    ("Additive",          "pbmc_ping_pair_model"),
]

PBMC_LOCO_SUMMARY_OVERRIDES: dict[str, dict] = {
    # Explicit model_filter / by_condition_filename per label: the pair-model result dir holds two model rows
    # (PING's pair model and the additive baseline) and two per-condition files without a "model" column, so
    # load_summary_row's defaults would pick the wrong one.
    "PING (EB)": {
        "model_filter": "ping_eb_pair_model",
        "by_condition_filename": "prediction_metrics_by_condition.csv",
    },
    "Additive": {
        "model_filter": "observed_single_drug_additive_baseline",
        "by_condition_filename": "additive_metrics_by_condition.csv",
    },
}

# Case-study methods for the main figure (the supplemental one shows every method).
PBMC_LOCO_MAIN_METHODS: list[tuple[str, str]] = [
    ("PING (EB)", "pbmc_ping_pair_model"),
]

PBMC_LOCO_CASE_STUDY = "Dasatinib_Tacrolimus (FK506)_CD3"

NORMAN_METHODS: list[tuple[str, str]] = [
    ("PING (EB)",           "norman_ping_programs_logcp10k_pairmodel/seed{s}"),
    # GEARS's program-space-projected directory; its summary.json carries elapsed_seconds, so the one pattern serves
    # timing and the case-study panels. Panel A's numbers come from norman_combo_seen_stratified.csv.
    ("GEARS",               "norman_gears_local_geo/seed{s}/projected"),
    ("scFoundation-GEARS",  "norman_scfoundation_gears_geo/seed{s}"),  # scored on its own fixed gene panel
    # CIPHER and scGen: these directories are read for timing only; their cosine and RRMSE come from
    # norman_combo_seen_stratified.csv.
    ("CIPHER",              "norman_cipher_logcp10k/seed{s}"),
    ("CIPHER (pflog)",      "norman_cipher_pflog_geo/seed{s}"),
    ("scGen",               "norman_scgen_logcp10k/seed{s}"),
    # SAMS-VAE uses every single-gene profile regardless of split (like CIPHER and scGen), so it is scored only on
    # combo_seen2 and is absent from the unseen-gene method lists. It is scored on its own gene panel.
    ("SAMS-VAE",            "samsvae_norman_ping/seed{s}"),
    # Scouter trains on the shared GEARS split, so it has the same held-out regime as PING and GEARS in every stratum;
    # projected from its full gene panel.
    ("Scouter",             "norman_scouter_geo/seed{s}/projected"),
    # AttentionPert runs on its own 5,025-gene panel (the full panel does not fit an 8 GB GPU) with the shared GEARS
    # split, and is scored in that gene space.
    ("AttentionPert",       "norman_attentionpert_hvg/seed{s}"),
    # "Additive" gets a dot in panel A from the stratified CSV; its case-study panel is drawn separately
    # (additive_baseline_pattern), and build_figure keeps it out of the per-method case-study grid.
    ("Additive",            "norman_additive_baseline_geo/seed{s}"),
]

PBMC_NEW_DRUG_METHODS: list[tuple[str, str]] = [
    ("PING (EB)", "pbmc_ping_new_drug_cvc_unified/seed{s}"),
    ("chemCPA",   "pbmc_chemcpa_new_drug_genespace/seed{s}/projected"),
    ("ARC/STATE", "pbmc_arc_state_new_drug_genespace/seed{s}/projected"),
    ("biolord",   "pbmc_biolord_new_drug_genespace/seed{s}/projected"),
]

# New-drug holdout: every method's summary has rows for "overall", "single", "pair_seen0" and "pair_seen1"; this figure
# is the single-drug holdout, so each method is filtered to group == "single".
PBMC_NEW_DRUG_SUMMARY_OVERRIDES: dict[str, dict] = {
    "PING (EB)": {"group_filter": "single", "by_condition_group_col": "prediction_role"},
    "chemCPA":   {"group_filter": "single", "by_condition_group_col": "prediction_role"},
    "biolord":   {"group_filter": "single", "by_condition_group_col": "prediction_role"},
    "ARC/STATE": {"group_filter": "single", "by_condition_group_col": "prediction_role"},
}

# Every method uses the plain observed_response.csv / predicted_response.csv names.
PBMC_NEW_DRUG_OBS_FILENAME_OVERRIDES: dict[str, str] = {}

NORMAN_SEEDS   = [1, 2, 3]

# K562 CRISPRi screen (GSE146194). GEARS's own output is per-condition mean expression; evaluate_gears_ping_metrics.py
# converts it to the metrics summary read here.
GSE146194_METHODS: list[tuple[str, str]] = [
    # PING's reported program-space result (not the gene-space reference run that only fixes the split).
    ("PING (EB)",      "gse146194_ping_programs_logcp10k_pairmodel/seed{s}"),
    # GEARS's projected directory: its metrics summary is a single row over the test conditions and has no "stratum"
    # column.
    ("GEARS",          "gse146194_gears_local/seed{s}/projected"),
    # Read for timing only.
    ("CIPHER",         "gse146194_cipher_logcp10k/seed{s}"),
    ("CIPHER (pflog)", "gse146194_cipher_pflog/seed{s}"),
    ("scGen",          "gse146194_scgen/seed{s}"),
    # No scFoundation-GEARS or AttentionPert run exists for this screen.
    ("SAMS-VAE",       "samsvae_gse146194_ping/seed{s}"),
    ("Scouter",        "gse146194_scouter/seed{s}/projected"),
    # The additive baseline from run_norman_additive_baseline.py.
    ("Additive",       "gse146194_additive_baseline/seed{s}"),
]
GSE146194_SEEDS = [7, 10, 15]

# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def load_summary_row(
    results_dir: Path,
    dir_pattern: str,
    seeds: list[int] = (0, 1, 2),
    summary_filename: str = "prediction_metrics_summary.csv",
    group_filter: Optional[str] = None,
    model_filter: Optional[str] = None,
    by_condition_filename: Optional[str] = None,
    by_condition_group_col: str = "group",
) -> Optional[dict]:
    rows = []
    for s in seeds:
        p = results_dir / dir_pattern.format(s=s) / summary_filename
        if not p.exists():
            continue
        df = pd.read_csv(p)
        if model_filter is not None:
            # Explicit model selection (e.g. picking out an unscaled
            # "observed_single_drug_additive_baseline" row for an "Additive"
            # dot) -- bypasses the default exclude-"baseline"-then-take-
            # first-row heuristic below, which exists specifically to keep
            # a genuine baseline row from being silently picked up as THE
            # model for labels that don't want it.
            df = df[df["model"] == model_filter]
        else:
            df = df[~df["model"].str.contains("baseline", case=False, na=False)]
        if group_filter is not None and "group" in df.columns:
            df = df[df["group"] == group_filter]
        if df.empty:
            continue
        row = df.iloc[0].copy()
        # RRMSE is recomputed from the sibling *_by_condition.csv, with the same model/group selection as the summary
        # row when that file has matching columns (a file with no "model" column holds one method and needs no
        # filtering).
        bc_name = by_condition_filename or summary_filename.replace("_summary.csv", "_by_condition.csv")
        bc_path = p.parent / bc_name
        if bc_path.exists():
            bc_df = pd.read_csv(bc_path)
            if "model" in bc_df.columns:
                bc_df = bc_df[bc_df["model"] == (model_filter if model_filter is not None else row["model"])]
            # The by-condition file's grouping column is not always "group": the new-drug directories use
            # "prediction_role".
            if group_filter is not None and by_condition_group_col in bc_df.columns:
                bc_df = bc_df[bc_df[by_condition_group_col] == group_filter]
            if not bc_df.empty and {"observed_norm", "residual_norm"} <= set(bc_df.columns):
                rrmse = pooled_rrmse(bc_df["observed_norm"], bc_df["residual_norm"])
                if np.isfinite(rrmse):
                    row["rrmse"] = rrmse
            # mean_cosine is recomputed the same way: a summary written by project_gene_response_to_programs.py has no
            # "group" column, so the filter above would otherwise leave the pooled value.
            if group_filter is not None and "cosine_observed_predicted" in bc_df.columns and not bc_df.empty:
                row["mean_cosine"] = float(bc_df["cosine_observed_predicted"].mean())
        rows.append(row)
    if not rows:
        return None
    all_indices = [set(r.index) for r in rows]
    common = all_indices[0].intersection(*all_indices[1:])
    numeric_cols = [c for c in rows[0].index if c in common and isinstance(rows[0][c], (int, float, np.floating))]
    averaged = {c: float(np.mean([r[c] for r in rows])) for c in numeric_cols}
    averaged["model"] = rows[0]["model"]
    return averaged


def load_timing(
    results_dir: Path,
    dir_pattern: str,
    seeds: list[int] = (0, 1, 2),
) -> Optional[float]:
    """Return mean wall-clock seconds across seeds.

    Checks two sources in order:
      1. summary.json → "elapsed_seconds"  (written by Python benchmark scripts)
      2. timing.json  → "wall_seconds"     (written by run_if_missing shell wrapper)

    If a method's seeds ran on a mix of devices (some cuda, some cpu), only
    the cuda seeds are averaged: a CPU/GPU mean is not a meaningful cost for
    either device (GSE146194 GEARS: 2.2h on GPU vs. ~100h on CPU; Norman
    Scouter: ~0.6h vs. 5.3h). A `projected` directory's summary.json carries
    the original run's elapsed_seconds but not its device, so the device is
    read from the run directory that holds it when missing.
    """
    times, devices = [], []
    for s in seeds:
        base = results_dir / dir_pattern.format(s=s)
        t, device = None, None
        for fname, key in [("summary.json", "elapsed_seconds"),
                            ("timing.json",  "wall_seconds")]:
            p = base / fname
            if p.exists():
                with open(p) as f:
                    d = json.load(f)
                if d.get(key) is not None:
                    t = float(d[key])
                    device = d.get("device")
                    break
        if t is None:
            continue
        if device is None and base.name.startswith("projected"):
            sibling = base.parent / "summary.json"
            if sibling.exists():
                with open(sibling) as f:
                    device = json.load(f).get("device")
        times.append(t)
        devices.append(str(device).lower().split(":")[0] if device is not None else None)
    if "cuda" in devices and "cpu" in devices:
        times = [t for t, dev in zip(times, devices) if dev == "cuda"]
    return float(np.mean(times)) if times else None


def load_condition_response(
    results_dir: Path,
    dir_pattern: str,
    condition_id: str,
    seed: int = 0,
    kind: str = "predicted",
    obs_filename: str = "observed_response.csv",
    pred_filename: str = "predicted_response.csv",
) -> Optional[np.ndarray]:
    fname = pred_filename if kind == "predicted" else obs_filename
    base = results_dir / dir_pattern.format(s=seed)
    p = base / fname
    if not p.exists():
        # fall back to canonical name (e.g. GEARS dirs don't have model-specific files)
        fallback = "predicted_response.csv" if kind == "predicted" else "observed_response.csv"
        p = base / fallback
    if not p.exists():
        return None
    df = pd.read_csv(p, index_col=0)
    if condition_id not in df.index:
        return None
    return df.loc[condition_id].to_numpy(dtype=float)


def load_condition_metrics(
    results_dir: Path,
    dir_pattern: str,
    condition_id: str,
    seeds: list[int] = (0, 1, 2),
    metrics_filename: str = "prediction_metrics_by_condition.csv",
    filters: Optional[dict[str, str]] = None,
) -> dict:
    """Metrics of one condition for one method. `filters` (e.g. {"model": "go_two_stage_pair_model", "target": "eb"})
    picks the row when the file holds several models or targets for the same condition_id; it is applied only to
    columns the file has."""
    rows = []
    for s in seeds:
        p = results_dir / dir_pattern.format(s=s) / metrics_filename
        if not p.exists():
            continue
        df = pd.read_csv(p)
        row = df[df["condition_id"] == condition_id]
        if filters:
            for col, val in filters.items():
                if col in row.columns:
                    row = row[row[col] == val]
        if not row.empty:
            rows.append(row.iloc[0])
    if not rows:
        return {}
    df_rows = pd.DataFrame(rows)
    return {
        "cosine":  float(df_rows["cosine_observed_predicted"].mean()),
        "relnorm": float(df_rows["relative_residual_norm"].mean()),
    }


def load_drug_names(
    results_dir: Path,
    dir_pattern: str,
    condition_id: str,
    seed: int = 0,
) -> tuple[Optional[str], Optional[str]]:
    """Return (drug_a_short, drug_b_short) short names for single-drug lookup."""
    p = results_dir / dir_pattern.format(s=seed) / "prediction_conditions.csv"
    if not p.exists():
        return None, None
    df = pd.read_csv(p)
    if "drug_a" not in df.columns or "drug_b" not in df.columns:
        # Genetic datasets use gene_a/gene_b instead -- no single-drug
        # decomposition to load here (they resolve their additive-baseline
        # panel via a standalone method entry instead).
        return None, None
    row = df[df["condition_id"] == condition_id]
    if row.empty:
        return None, None
    return str(row.iloc[0]["drug_a"]), str(row.iloc[0]["drug_b"])


def load_single_drug_responses(
    results_dir: Path,
    dir_pattern: str,
    drug_a: str,
    drug_b: str,
    seeds: list[int] = (0, 1, 2),
) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    frames_a, frames_b = [], []
    for s in seeds:
        p = results_dir / dir_pattern.format(s=s) / "single_drug_observed_response.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p, index_col=0)
        if drug_a in df.index:
            frames_a.append(df.loc[drug_a].to_numpy(dtype=float))
        if drug_b in df.index:
            frames_b.append(df.loc[drug_b].to_numpy(dtype=float))
    r_a = np.mean(frames_a, axis=0) if frames_a else None
    r_b = np.mean(frames_b, axis=0) if frames_b else None
    return r_a, r_b


def load_observed_mean(
    results_dir: Path,
    methods: list[tuple[str, str]],
    condition_id: str,
    seed: int = 0,
    obs_filename: str = "observed_response.csv",
) -> Optional[np.ndarray]:
    """Load observed response from the first method that has it."""
    for _, pat in methods:
        vec = load_condition_response(results_dir, pat, condition_id, seed, "observed",
                                       obs_filename=obs_filename)
        if vec is not None:
            return vec
    return None


def best_and_worst(
    methods: list[tuple[str, str]],
    summaries: dict[str, dict],
    metric: str = "mean_cosine",
    n_best: int = 3,
    n_worst: int = 2,
) -> list[tuple[str, str]]:
    scored = [
        (label, pat, summaries[label][metric])
        for label, pat in methods
        if label in summaries
    ]
    scored.sort(key=lambda x: x[2], reverse=True)
    selected = scored[:n_best] + scored[-(n_worst):]
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for label, pat, _ in selected:
        if label not in seen:
            seen.add(label)
            out.append((label, pat))
    return out


# ---------------------------------------------------------------------------
# Axis drawing helpers
# ---------------------------------------------------------------------------

# Solid mid-grey for the "Additive" dot in panel A; the lighter ADD_GRAY is used for its case-study panels and timing
# bars.
ADDITIVE_SCATTER_GREY = "#8C877E"
# Green "better-direction" arrows on the panel-A axes.
ARROW_GREEN = "#3C7A34"


def panelA_direction_arrows(ax: plt.Axes, xlab, ylab) -> None:
    """Green 'better-direction' arrows for a cosine-vs-RRMSE panel, drawn as an
    inline extension of the axis-label text.

    Each arrow is anchored to its axis label's own bounding box (``xycoords`` =
    the Text artist), so it sits immediately after the text, matches its scale,
    and moves with it -- reading as part of the label rather than a mark
    floating in the margin. Real arrows (not ↑/↓ glyphs) because the y-label is
    rotated 90 deg, so a glyph there could not point down. x: rightward = higher
    cosine better; y: downward = lower RRMSE better. Shared by ``draw_scatter``
    and the PBMC-dosage panel A.
    """
    akw = dict(annotation_clip=False,
               arrowprops=dict(arrowstyle="-|>", color=ARROW_GREEN, lw=0.8,
                               mutation_scale=8, shrinkA=0, shrinkB=0))
    ax.annotate("", xycoords=xlab, xytext=(1.04, 0.45), xy=(1.17, 0.45), **akw)
    ax.annotate("", xycoords=ylab, xytext=(0.5, -0.05), xy=(0.5, -0.24), **akw)


def draw_scatter(
    ax: plt.Axes,
    methods: list[tuple[str, str]],
    summaries: dict[str, dict],
    x_key: str = "mean_cosine",
    y_key: str = "rrmse",
    x_label: str = "Mean cosine similarity (direction)",
    y_label: str = "RRMSE (magnitude)",
    display_label_overrides: Optional[dict[str, str]] = None,
    min_cluster_size: Optional[int] = None,
    inset_corner: Optional[str] = None,
    legend_loc_override: Optional[str] = None,
    show_inset: bool = True,
    show_legend: bool = True,
) -> None:
    from matplotlib.lines import Line2D
    # Display-only relabelling: `label` stays the key for every lookup; only the drawn text changes.
    _disp = lambda l: (display_label_overrides or {}).get(l, l)
    # Drop any trailing ↑/↓ glyph from caller-supplied labels -- panel A
    # shows the "better" direction with green arrows drawn just
    # outside the axes (below for x, left for y).
    def _strip_arrow_glyph(s: str) -> str:
        s = s.rstrip()
        for _glyph in ("↑", "↓"):
            if s.endswith(_glyph):
                s = s[: -len(_glyph)].rstrip()
        return s
    x_label = _strip_arrow_glyph(x_label)
    y_label = _strip_arrow_glyph(y_label)
    legend_handles = []
    plotted: list[tuple[float, float, str, bool]] = []  # (x, y, color, is_additive)
    for label, _ in methods:
        if label not in summaries:
            continue
        row = summaries[label]
        x = row.get(x_key)
        y = row.get(y_key)
        if x is None or y is None:
            continue
        color = METHOD_COLORS.get(label, FALLBACK_COLOR)
        if label == "Additive":
            # "Additive" is a baseline by construction: a neutral grey fill keeps it distinct from the colour-coded
            # methods.
            plot_color = ADDITIVE_SCATTER_GREY
            # Small dots, so the zoom inset's indicator rectangle does not overlap the dots it surrounds.
            ax.scatter(x, y, color=plot_color, s=22, alpha=0.95, zorder=6,
                       edgecolors="white", linewidths=0.4)
            legend_handles.append(
                Line2D([0], [0], marker="o", color="w", markerfacecolor=plot_color,
                       markersize=5, label=_disp(label))
            )
        else:
            plot_color = color
            # alpha < 1 so overlapping dots show as a darker region.
            ax.scatter(x, y, color=plot_color, s=22, alpha=0.75, zorder=5,
                       edgecolors="white", linewidths=0.4)
            legend_handles.append(
                Line2D([0], [0], marker="o", color="w", markerfacecolor=plot_color,
                       markersize=5, label=_disp(label))
            )
        plotted.append((x, y, plot_color, label == "Additive"))
    ax.axhline(0, color=ZERO_LINE, lw=0.5, ls="--")
    # RRMSE = 1 is the no-skill level (a residual as large as the observed response, no better than predicting zero).
    if y_key == "rrmse":
        ax.axhline(1, color=ZERO_LINE, lw=0.5, ls="--")
    # Labels keep matplotlib's default placement (so panel A lines up with the
    # other panels); the green direction arrows added at the end of this
    # function are anchored to these label artists' own bounding boxes.
    _xlab = ax.set_xlabel(x_label, fontsize=7)
    _ylab = ax.set_ylabel(y_label, fontsize=7)
    ax.tick_params(labelsize=6.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    # Legend is created at the very end (after the zoom inset is placed) so its
    # location can be steered clear of the inset.
    legend_loc = "best"
    # --- Cosine axis always spans at least [0, 1] ---
    if x_key == "mean_cosine":
        lo, hi = ax.get_xlim()
        ax.set_xlim(min(lo, 0.0), max(hi, 1.0))

    # --- Zoom inset when a majority of methods' cosines are bunched together ---
    # Pinning the full [0, 1] range above can crush a tight cluster of methods
    # (e.g. all_singles_main, where the 3 PING variants sit within ~0.02 of
    # each other while a couple of GEARS variants trail far below and blow the
    # overall span past the threshold). Trigger on the tightest window that
    # still covers a strict majority of methods, and zoom the inset to just
    # that window rather than to every point.
    if show_inset and x_key == "mean_cosine" and len(plotted) >= 2:
        by_x = sorted(plotted, key=lambda p: p[0])
        xs_sorted = [p[0] for p in by_x]
        # min_cluster_size overrides the window size searched below (default: a strict majority of the plotted methods),
        # for figures whose tight cluster is a minority.
        n_maj = min_cluster_size if min_cluster_size is not None else len(xs_sorted) // 2 + 1
        n_maj = max(2, min(n_maj, len(xs_sorted)))
        win_i, win_span = 0, float("inf")
        for i in range(len(xs_sorted) - n_maj + 1):
            span = xs_sorted[i + n_maj - 1] - xs_sorted[i]
            if span < win_span:
                win_span, win_i = span, i
        if win_span < 0.25:
            lo_x, hi_x = xs_sorted[win_i], xs_sorted[win_i + n_maj - 1]
            # The padding sets indicate_inset_zoom's rectangle on the main panel as well as the inset's crop; too little
            # puts the box border on top of a dot.
            x_pad = max(win_span * 0.35, 1.5e-2)
            # Everything falling inside the majority window (with a little slack)
            # -- usually the majority itself plus any near neighbour.
            cluster = [p for p in plotted if lo_x - x_pad <= p[0] <= hi_x + x_pad]
            xs_c = [p[0] for p in cluster]
            ys_c = [p[1] for p in cluster]
            xlim_a, ylim_a = ax.get_xlim(), ax.get_ylim()
            cx_frac = (sum(xs_c) / len(xs_c) - xlim_a[0]) / max(xlim_a[1] - xlim_a[0], 1e-9)
            cy_frac = (sum(ys_c) / len(ys_c) - ylim_a[0]) / max(ylim_a[1] - ylim_a[0], 1e-9)
            # Keep the inset on the left (the high-cosine cluster and its zoom
            # rectangle own the right side) and low (the low-cosine/low-error
            # corner is essentially always empty) -- unless the cluster itself
            # sits in that lower-left corner, in which case go upper-left. The
            # legend then takes whichever left corner the inset didn't.
            _corner_xy = {
                "lower_left": (0.13, 0.12), "upper_left": (0.13, 0.55),
                "lower_right": (0.60, 0.12), "upper_right": (0.60, 0.60),
            }
            _corner_legend = {
                "lower_left": "upper left", "upper_left": "lower left",
                "lower_right": "upper left", "upper_right": "lower left",
            }
            if inset_corner is not None:
                x0, y0 = _corner_xy[inset_corner]
                legend_loc = _corner_legend[inset_corner]
            else:
                x0, y0, legend_loc = free_inset_position(ax, plotted, cx_frac, cy_frac)
            axins = ax.inset_axes([x0, y0, INSET_W, INSET_H])
            axins.set_facecolor("white")
            for px, py, pcolor, is_add in cluster:
                # Larger than the base panel-A dots (s=22) so the inset reads
                # clearly as a magnified view rather than a second scatter.
                axins.scatter(px, py, color=pcolor, s=46,
                              alpha=0.95 if is_add else 0.8,
                              zorder=6 if is_add else 5,
                              edgecolors="white", linewidths=0.4)
            y_span = (max(ys_c) - min(ys_c)) if len(ys_c) >= 2 else 1.0
            # 0.35/0.02, matching x_pad just above and for the same reason.
            y_pad = max(y_span * 0.35, 0.02)
            y_lo_i, y_hi_i = min(ys_c) - y_pad, max(ys_c) + y_pad
            if y_lo_i <= 0.0 <= y_hi_i:
                axins.axhline(0, color=ZERO_LINE, lw=0.5, ls="--")
            axins.set_xlim(min(xs_c) - x_pad, max(xs_c) + x_pad)
            axins.set_ylim(y_lo_i, y_hi_i)
            axins.locator_params(axis="both", nbins=3)
            axins.tick_params(labelsize=5, length=2, pad=1)
            for s in axins.spines.values():
                s.set_edgecolor(IDENTITY_LINE)
                s.set_linewidth(0.6)
            _inset_ind = ax.indicate_inset_zoom(axins, edgecolor=IDENTITY_LINE, lw=0.7, alpha=0.6)
            # Show only the top-left and bottom-right connector lines (indices
            # 1 and 2 of the LL/UL/LR/UR tuple) instead of matplotlib's
            # auto-picked pair.
            _connectors = getattr(_inset_ind, "connectors", None)
            if _connectors is None and isinstance(_inset_ind, (tuple, list)) and len(_inset_ind) >= 2:
                _connectors = _inset_ind[1]
            if _connectors is not None:
                for _i, _conn in enumerate(_connectors):
                    _conn.set_visible(_i in (1, 2))

    panelA_direction_arrows(ax, _xlab, _ylab)

    if legend_handles and show_legend:
        # Explicit override, applied last: the corner logic above only ever picks a left-side location.
        ax.legend(handles=legend_handles, fontsize=5.5, framealpha=0.88,
                  loc=legend_loc_override or legend_loc, handlelength=0.8,
                  handletextpad=0.4, borderpad=0.5, labelspacing=0.3)


INSET_W, INSET_H = 0.36, 0.33
# Legend footprint (axes fraction) in each left corner, for the 7--11 entry legends panel A carries.
LEGEND_BOX = {"lower left": (0.0, 0.0, 0.34, 0.34), "upper left": (0.0, 0.62, 0.34, 1.0)}


def free_inset_position(ax: plt.Axes, plotted: list, cx_frac: float, cy_frac: float) -> tuple[float, float, str]:
    """Pick a zoom-inset position (axes fraction) that covers no plotted point and not the legend.

    Candidates are tried in order of preference -- left side first, low before high (the low-cosine,
    low-error corner is usually empty), then the middle and right -- each paired with the left
    corner its legend takes. A candidate is rejected if any point (with a dot-sized margin) or the
    legend box falls inside it. If none is free, the one covering the fewest points is used.
    """
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    pts = [((px - xlim[0]) / max(xlim[1] - xlim[0], 1e-9), (py - ylim[0]) / max(ylim[1] - ylim[0], 1e-9))
           for px, py, *_ in plotted]
    low_left_first = not (cx_frac < 0.45 and cy_frac < 0.45)
    candidates = [((0.13, 0.12), "upper left"), ((0.13, 0.55), "lower left")]
    if not low_left_first:
        candidates.reverse()
    candidates += [((0.38, 0.10), "lower left"), ((0.38, 0.60), "lower left"),
                   ((0.60, 0.12), "upper left"), ((0.60, 0.60), "lower left")]
    margin = 0.03

    def covered(x0: float, y0: float, legend_loc: str) -> int:
        n = sum(x0 - margin <= u <= x0 + INSET_W + margin and y0 - margin <= v <= y0 + INSET_H + margin
                for u, v in pts)
        lx0, ly0, lx1, ly1 = LEGEND_BOX[legend_loc]
        overlaps_legend = lx0 < x0 + INSET_W and x0 < lx1 and ly0 < y0 + INSET_H and y0 < ly1
        return n + (100 if overlaps_legend else 0)

    scored = [(covered(x0, y0, loc), i, x0, y0, loc) for i, ((x0, y0), loc) in enumerate(candidates)]
    _, _, x0, y0, loc = min(scored)
    return x0, y0, loc


def draw_method_panel(
    ax: plt.Axes,
    label: str,
    observed: np.ndarray,
    predicted: np.ndarray,
    metrics: dict,
    n_prog: int,
    prog_labels: list[str],
    show_ylabel: bool = False,
    highlight: bool = False,
    ylim: Optional[tuple[float, float]] = None,  # shared axis range; falls back to this panel's own range
    ylabel: str = "Program score Δ",
    display_label: Optional[str] = None,
) -> None:
    # `label` stays the real internal identifier for the color lookup;
    # `display_label` (defaulting to `label`) is what actually gets drawn in
    # the title -- keeps this decoupled from a cosmetic display-name
    # substitution even if the two labels happen to share a color today
    # (see draw_scatter's matching comment for why the split exists).
    color = METHOD_COLORS.get(label, FALLBACK_COLOR)
    display_label = label if display_label is None else display_label

    # Observed on the x-axis, predicted on the y-axis, in every case-study panel.
    ax.scatter(observed, predicted, color=color, s=22, alpha=0.80,
               edgecolors="white", linewidths=0.3, zorder=3)

    # identity line (y = x); shared across panels when ylim is given, else
    # spans this panel's own predicted+observed range
    if ylim is not None:
        lim = ylim
    else:
        all_vals = np.concatenate([predicted, observed])
        vmin, vmax = float(all_vals.min()), float(all_vals.max())
        pad = 0.10 * max(vmax - vmin, 1e-6)
        lim = (vmin - pad, vmax + pad)
    ax.plot(lim, lim, color=IDENTITY_LINE, lw=0.8, ls="--", zorder=1)
    ax.set_xlim(lim)
    ax.set_ylim(lim)

    rn  = metrics.get("relnorm", float("nan"))
    cos = metrics.get("cosine",  float("nan"))
    # A method whose result directory has no prediction_metrics_by_condition.csv
    # (e.g. Norman's CIPHER (pflog)) has no stored metrics for the title.
    # Fall back to the same two metrics computed directly
    # from the response vectors this panel is plotting.
    if not (np.isfinite(rn) and np.isfinite(cos)):
        obs_vec = np.asarray(observed, dtype=float)
        pred_vec = np.asarray(predicted, dtype=float)
        if np.isfinite(cosine(obs_vec, pred_vec)):
            rn = relative_residual_norm(obs_vec, pred_vec)
            cos = cosine(obs_vec, pred_vec)
    ax.set_title(
        f"{display_label}\nrel.norm={rn:.3f}  cosine={cos:.3f}",
        fontsize=8,
        fontweight="bold" if highlight else "normal",
        color=color if highlight else INK,
    )
    ax.set_xlabel("Observed", fontsize=7)
    if show_ylabel:
        ax.set_ylabel(f"Predicted {ylabel}", fontsize=7)
    ax.tick_params(labelsize=6.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.18)


def draw_speed(
    ax: plt.Axes,
    methods: list[tuple[str, str]],
    timings: dict[str, float],
    inline: bool = False,
    log_scale: bool = True,
    display_label_overrides: Optional[dict[str, str]] = None,
) -> None:
    available = [(label, timings[label]) for label, _ in methods if label in timings]
    if not available:
        ax.text(0.5, 0.5, "timing data unavailable", ha="center", va="center",
                transform=ax.transAxes, fontsize=8, color=NODATA_GREY)
        ax.axis("off")
        return
    labels, times = zip(*available)
    colors = [METHOD_COLORS.get(l, FALLBACK_COLOR) for l in labels]
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, times, color=colors, height=0.55, edgecolor="none")
    ax.set_yticks(y_pos)
    # Cosmetic-only substitution (see draw_scatter's matching comment) --
    # `labels` above stays the real internal identifier for the color lookup.
    display_labels = [(display_label_overrides or {}).get(l, l) for l in labels]
    ax.set_yticklabels(display_labels, fontsize=7)
    if inline:
        # Move labels to the right so they don't overflow into the adjacent panel
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")
    ax.set_xlabel("Wall-clock time (seconds)", fontsize=8)
    if log_scale:
        ax.set_xscale("log")
        # Suppress minor-tick labels: on a narrow log range matplotlib's decade-fraction labels overlap.
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.tick_params(axis="x", labelsize=7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    # No per-bar numeric text: the log-scale tick labels are the only numeric readout.


def pick_case_favoring_ping(
    sub: pd.DataFrame,
    comparison_obs: pd.DataFrame,
    comparison_pred: pd.DataFrame,
    fallback: str,
    cosine_col: str = "cosine_observed_predicted",
    relnorm_col: str = "relative_residual_norm",
) -> str:
    """Pick the case-study condition. Among `sub` (PING's per-condition metrics, already restricted to the stratum, model
    and target shown and to conditions every loaded method has), prefer a condition where PING clearly beats
    `comparison_obs` / `comparison_pred` (the method drawn in the other case-study panel) on relative residual norm,
    with cosine as the tie-break. PING's cosine alone is often near 1 for every candidate and says nothing about the
    comparison method.

    Tiers, loosest last: a lower relative residual norm with cosine not worse; a lower relative residual norm alone;
    not worse on both; no filter. Within the first tier that has candidates, the condition with PING's smallest
    relative residual norm is taken.
    """
    if sub.empty:
        return fallback
    comp_cosine: dict = {}
    comp_relnorm: dict = {}
    for cond in sub["condition_id"]:
        cond_s = str(cond)
        if cond_s not in comparison_obs.index or cond_s not in comparison_pred.index:
            continue
        o = comparison_obs.loc[cond_s].to_numpy(dtype=float)
        pr = comparison_pred.loc[cond_s].to_numpy(dtype=float)
        comp_cosine[cond] = cosine(o, pr)
        comp_relnorm[cond] = relative_residual_norm(o, pr)
    sub = sub.assign(
        _cmp_cosine=sub["condition_id"].map(comp_cosine),
        _cmp_relnorm=sub["condition_id"].map(comp_relnorm),
    ).dropna(subset=["_cmp_cosine", "_cmp_relnorm"])
    if sub.empty:
        return fallback
    tiers = [
        (sub[relnorm_col] < sub["_cmp_relnorm"]) & (sub[cosine_col] >= sub["_cmp_cosine"]),
        sub[relnorm_col] < sub["_cmp_relnorm"],
        (sub[relnorm_col] <= sub["_cmp_relnorm"]) & (sub[cosine_col] >= sub["_cmp_cosine"]),
    ]
    chosen = sub
    for mask in tiers:
        candidate = sub[mask]
        if not candidate.empty:
            chosen = candidate
            break
    return str(chosen.loc[chosen[relnorm_col].idxmin(), "condition_id"])


# ---------------------------------------------------------------------------
# Main figure builder
# ---------------------------------------------------------------------------

def build_figure(
    title: str,
    methods: list[tuple[str, str]],
    summaries: dict[str, dict],
    timings: dict[str, float],
    case_study_id: str,
    results_dir: Path,
    out_path: Path,
    x_key: str = "mean_cosine",
    y_key: str = "rrmse",
    x_label: str = "Mean cosine similarity (direction) ↑",
    y_label: str = "RRMSE (magnitude) ↓",
    supplemental: bool = False,
    n_best: int = 3,
    n_worst: int = 2,
    case_study_seed: int = 0,
    case_study_obs_file: str = "observed_response.csv",
    case_study_pred_file: str = "predicted_response.csv",
    case_study_top_n_genes: Optional[int] = None,
    reference_method_pattern: Optional[str] = None,
    single_drug_source_pattern: Optional[str] = None,
    panel_ylabel: str = "Program score Δ",
    show_drug_header: bool = True,
    highlighted_method: Optional[str] = None,
    case_methods_override: Optional[list] = None,
    obs_filename_overrides: Optional[dict[str, str]] = None,
    pred_filename_overrides: Optional[dict[str, str]] = None,
    metrics_filter_overrides: Optional[dict[str, dict[str, str]]] = None,
    metrics_filename_overrides: Optional[dict[str, str]] = None,
    case_study_id_overrides: Optional[dict[str, str]] = None,
    dynamic_panel_ylim: bool = False,
    dynamic_ylim_methods: Optional[set[str]] = None,
    main_case_method: Optional[str] = None,
    additive_baseline_pattern: Optional[str] = None,
    display_label_overrides: Optional[dict[str, str]] = None,
    min_cluster_size: Optional[int] = None,
    inset_corner: Optional[str] = None,
    case_dir_overrides: Optional[dict[str, str]] = None,
    legend_loc_override: Optional[str] = None,
    show_inset: bool = True,
) -> None:
    # Cosmetic-only text substitution, threaded through to draw_scatter/
    # draw_speed/the case-study panel titles below -- see draw_scatter's
    # own comment on why this exists as a separate rendering-only layer
    # rather than a change to `methods`'/summaries'/timings' real keys.
    _disp = lambda l: (display_label_overrides or {}).get(l, l)
    # --- Which methods appear in the case study row ---
    # A literal "Additive" entry has its own panel below when additive_baseline_pattern is set; keep it out of the per-
    # method grid.
    case_eligible_methods = [
        m for m in methods if not (additive_baseline_pattern and m[0] == "Additive")
    ]
    # Per-label directory override for the case-study row only: `methods` still serves panels A/B (a method's timing is
    # in its native directory), while the response panels read the program-space-projected directory.
    if case_dir_overrides:
        case_eligible_methods = [
            (label, case_dir_overrides.get(label, pat)) for label, pat in case_eligible_methods
        ]
    if supplemental:
        case_methods = [m for m in case_eligible_methods if m[0] in summaries]
    elif case_methods_override is not None:
        # Main figure: an explicit curated list instead of automatic best/worst.
        case_methods = [m for m in case_methods_override if m[0] in summaries]
    else:
        case_methods = best_and_worst(case_eligible_methods, summaries, metric=x_key,
                                       n_best=n_best, n_worst=n_worst)
        # Ensure the pinned highlighted method is always included
        if highlighted_method and not any(l == highlighted_method for l, _ in case_methods):
            pinned = next(((l, p) for l, p in methods if l == highlighted_method), None)
            if pinned:
                case_methods = [pinned] + case_methods
    if not case_methods:
        case_methods = [m for m in case_eligible_methods if m[0] in summaries]

    n_case = max(len(case_methods), 1)
    has_timing = any(label in timings for label, _ in methods)
    # Use first available method pattern to load drug names
    ref_pat = reference_method_pattern or (case_methods[0][1] if case_methods else None)

    # --- Load case study data ---
    observed = load_observed_mean(results_dir, case_methods or methods, case_study_id,
                                   seed=case_study_seed, obs_filename=case_study_obs_file)

    # --- Resolve the additive-baseline panel's data source ---
    # Preferred: a directory pattern for a genuine standalone additive-baseline
    # result (e.g. Norman/GSE146194's own run_norman_additive_baseline.py
    # output) -- deliberately NOT part of `methods` (it shouldn't compete in
    # the scatter/timing panels, matching the dosage figure's existing
    # "Additive is deliberately excluded" precedent). Fallback: the drug-pair
    # single-component decomposition (delta_A + delta_B) the PBMC panel uses,
    # computed from each drug's own single-drug response -- used when no
    # standalone pattern was given.
    additive_pat = additive_baseline_pattern

    drug_a, drug_b = (None, None)
    r_a, r_b = (None, None)
    if additive_pat is None and ref_pat is not None and show_drug_header:
        drug_a, drug_b = load_drug_names(results_dir, ref_pat, case_study_id,
                                          seed=case_study_seed)
        if drug_a and drug_b:
            # Try dedicated source first, then fall back to ref_pat
            drug_src = single_drug_source_pattern or ref_pat
            r_a, r_b = load_single_drug_responses(
                results_dir, drug_src, drug_a, drug_b,
                seeds=list(range(3)),
            )

    global_idx: Optional[np.ndarray] = None
    if observed is not None and case_study_top_n_genes is not None:
        baseline = np.zeros(len(observed))
        global_idx = np.argsort(np.abs(observed - baseline))[-case_study_top_n_genes:]
        observed = observed[global_idx]

    n_prog = len(observed) if observed is not None else 30
    prog_labels = [f"P{i+1}" for i in range(n_prog)]

    # Shared y-limits over every value in any bar panel, so the single, additive and per-method panels are comparable.
    # Skipped when dynamic_panel_ylim is set. dynamic_ylim_methods lists methods scored in a different response space:
    # they are left out of the shared window and auto-scale on their own.
    shared_ylim: Optional[tuple[float, float]] = None
    if observed is not None and not dynamic_panel_ylim:
        all_vals = list(observed)
        if r_a is not None:
            all_vals.extend(r_a)
        if r_b is not None:
            all_vals.extend(r_b)
        if r_a is not None and r_b is not None:
            all_vals.extend(r_a + r_b)
        # Include the Additive panel's own observed and predicted values when it comes from a standalone
        # additive_baseline_pattern: a projected response can sit on a different scale from PING's.
        if additive_pat is not None:
            add_case_id = (case_study_id_overrides or {}).get("Additive", case_study_id)
            for kind in ("observed", "predicted"):
                vals = load_condition_response(
                    results_dir, additive_pat, add_case_id, seed=case_study_seed,
                    kind=kind, obs_filename=case_study_obs_file, pred_filename=case_study_pred_file,
                )
                if vals is not None:
                    all_vals.extend(vals)
        # Include every other case-study method's values too: with case_study_id_overrides a method's response can be on
        # a very different scale.
        obs_over = obs_filename_overrides or {}
        pred_over = pred_filename_overrides or {}
        for label, pat in case_methods or methods:
            if dynamic_ylim_methods and label in dynamic_ylim_methods:
                continue
            method_case_id = (case_study_id_overrides or {}).get(label, case_study_id)
            for kind, fname_over, default_fname in (
                ("observed", obs_over, case_study_obs_file),
                ("predicted", pred_over, case_study_pred_file),
            ):
                vals = load_condition_response(
                    results_dir, pat, method_case_id, seed=case_study_seed, kind=kind,
                    obs_filename=fname_over.get(label, default_fname),
                    pred_filename=pred_over.get(label, case_study_pred_file),
                )
                if vals is not None:
                    all_vals.extend(vals)
        arr = np.array(all_vals)
        pad = 0.12 * max(arr.max() - arr.min(), 1e-6)
        shared_ylim = (float(arr.min() - pad), float(arr.max() + pad))

    # --- Figure dimensions ---
    MAX_CASE_COLS = 4
    # 2x2 blueprint triggers whenever the additive-baseline panel has real
    # data to show, from either resolution path above.
    # r_a/r_b come from a possibly-different program-space rank than
    # `observed` (methods aren't always fit at the same rank);
    # guard against that mismatch here so it degrades to "no data"
    # rather than crashing matplotlib downstream.
    r_ab_dim_matches = (
        r_a is not None and r_b is not None and observed is not None
        and len(r_a) == len(observed)
    )
    if r_a is not None and r_b is not None and observed is not None and not r_ab_dim_matches:
        warnings.warn(
            f"[{title!r}] additive-baseline panel dimension mismatch "
            f"(single-drug dim={len(r_a)}, shared observed dim={len(observed)}); "
            f"treating as unavailable.",
            stacklevel=2,
        )
    has_additive = additive_pat is not None or r_ab_dim_matches
    has_header = has_additive

    # Sort case methods by performance (best first) for display
    case_scored = [
        (label, pat, summaries.get(label, {}).get(x_key, 0.0))
        for label, pat in case_methods
    ]
    case_scored.sort(key=lambda x: x[2], reverse=True)
    _pin = main_case_method or highlighted_method
    top_label = _pin if (_pin and any(l == _pin for l, _, _ in case_scored)) else (case_scored[0][0] if case_scored else None)

    # Panel C's target: explicitly pinned method if resolvable, else the
    # top-scoring case method.
    main_case_entry: Optional[tuple[str, str]] = None
    if main_case_method:
        main_case_entry = next(((l, p) for l, p in methods if l == main_case_method), None)
    if main_case_entry is None and case_scored:
        main_case_entry = (case_scored[0][0], case_scored[0][1])

    def _render_one_case_panel(ax, label: str, pat: str, show_ylabel: bool, highlight: bool) -> None:
        # Per-label condition id, for methods that name the same pair differently (PBMC new-drug pairs).
        method_case_id = (case_study_id_overrides or {}).get(label, case_study_id)
        # Load this method's own observed so panels in different gene spaces
        # (e.g. CIPHER raw-count vs PING log-norm) each show their own scale.
        method_obs_file = (obs_filename_overrides or {}).get(label, case_study_obs_file)
        method_obs = load_condition_response(
            results_dir, pat, method_case_id, seed=case_study_seed,
            kind="observed",
            obs_filename=method_obs_file,
        )
        # Per-label predicted-response file, for labels that share one directory.
        method_pred_file = (pred_filename_overrides or {}).get(label, case_study_pred_file)
        pred = load_condition_response(
            results_dir, pat, method_case_id, seed=case_study_seed,
            kind="predicted",
            obs_filename=case_study_obs_file,
            pred_filename=method_pred_file,
        )
        # Pick top genes within this method's own observed vector
        if method_obs is not None and case_study_top_n_genes is not None \
                and len(method_obs) > case_study_top_n_genes:
            m_idx = np.argsort(np.abs(method_obs))[-case_study_top_n_genes:]
            obs_panel  = method_obs[m_idx]
            pred_panel = pred[m_idx] if pred is not None else None
        elif method_obs is not None:
            obs_panel  = method_obs
            pred_panel = pred
        else:
            # Fall back to shared observed with shared global_idx
            obs_panel  = observed
            pred_panel = pred
            if global_idx is not None and pred_panel is not None:
                try:
                    pred_panel = pred_panel[global_idx]
                except IndexError:
                    pred_panel = None

        met_kwargs: dict = {}
        met_filename = (metrics_filename_overrides or {}).get(label)
        if met_filename is not None:
            met_kwargs["metrics_filename"] = met_filename
        met = load_condition_metrics(
            results_dir, pat, method_case_id, seeds=[case_study_seed],
            filters=(metrics_filter_overrides or {}).get(label),
            **met_kwargs,
        )
        if obs_panel is None or pred_panel is None:
            warnings.warn(
                f"[{title!r}] no case-study data for method {label!r} "
                f"(case_study_id={method_case_id!r}, dir_pattern={pat!r}, "
                f"obs_filename={method_obs_file!r}); rendering blank panel.",
                stacklevel=2,
            )
            ax.text(0.5, 0.5, "no data", ha="center", va="center",
                    transform=ax.transAxes, fontsize=8, color=NODATA_GREY)
            ax.set_title(_disp(label), fontsize=8)
            ax.axis("off")
        else:
            draw_method_panel(
                ax, label, obs_panel, pred_panel, met, n_prog, prog_labels,
                show_ylabel=show_ylabel,
                highlight=highlight,
                ylim=None if (dynamic_ylim_methods and label in dynamic_ylim_methods) else shared_ylim,
                ylabel=panel_ylabel,
                display_label=_disp(label),
            )

    def _render_method_panels(axes: list) -> None:
        for i, (label, pat, _) in enumerate(case_scored):
            _render_one_case_panel(axes[i], label, pat, show_ylabel=(i == 0), highlight=(label == top_label))

    # Compact mode: no header, all methods + scatter (+ timing) fit in one row.
    compact = not has_header and n_case + 1 + int(has_timing) <= MAX_CASE_COLS
    # The single-row (compact) layout is for supplemental figures only; every main figure uses the 2x2 layout.
    compact = compact and supplemental
    compact_timing = compact and has_timing
    # The supplemental figures do not repeat panel A's scatter.
    n_grid_cols = (n_case + int(compact_timing)) if compact else MAX_CASE_COLS

    fig_w = max(9, 2.8 * n_grid_cols + 0.5)

    ax_add = None  # set in standard layout when header is drawn

    if compact:
        # --- Compact single-row layout ---
        outer_heights = [3.2]
        if has_timing and not compact_timing:
            outer_heights.append(outer_heights[0])
        fig_h = sum(outer_heights) + 0.9
        fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
        fig.suptitle(title, fontsize=10, fontweight="bold", y=0.97)
        outer_gs = GridSpec(len(outer_heights), 1, figure=fig,
                            height_ratios=outer_heights,
                            hspace=0.3, left=0.07, right=0.98,
                            top=0.83, bottom=0.10)

        gs_row = GridSpecFromSubplotSpec(1, n_grid_cols,
                                         subplot_spec=outer_gs[0], wspace=0.25)
        method_axes = [fig.add_subplot(gs_row[i]) for i in range(n_case)]
        _render_method_panels(method_axes)

        if compact_timing:
            ax_speed = fig.add_subplot(gs_row[-1])
            draw_speed(ax_speed, methods, timings, display_label_overrides=display_label_overrides)
            ax_speed.set_title("Wall-clock time", fontsize=8)
        elif has_timing:
            ax_speed = fig.add_subplot(outer_gs[1])
            draw_speed(ax_speed, methods, timings, display_label_overrides=display_label_overrides)
            ax_speed.set_title("Wall-clock time (log scale)", fontsize=8)

        label_order = list(method_axes)
        if has_timing:
            label_order.append(ax_speed)
        label_axes(label_order)

    elif not supplemental:
        # --- Main layout: overview | timing | top-method | additive (no figure title: the caption carries it) ---
        fig, (ax_scatter, ax_speed, ax_top, ax_add) = main_figure_axes()

        # overview scatter
        draw_scatter(ax_scatter, methods, summaries, x_key, y_key, x_label, y_label,
                      display_label_overrides=display_label_overrides,
                      min_cluster_size=min_cluster_size, inset_corner=inset_corner,
                      legend_loc_override=legend_loc_override, show_inset=show_inset, show_legend=False)

        # additive-baseline panel
        if additive_pat is not None:
            _render_one_case_panel(ax_add, "Additive", additive_pat,
                                    show_ylabel=False, highlight=False)
        elif r_ab_dim_matches:
            met_add = load_condition_metrics(
                results_dir, ref_pat, case_study_id,
                metrics_filename="additive_metrics_by_condition.csv",
            ) if ref_pat else None
            draw_method_panel(
                ax_add, "Additive", observed, r_a + r_b, met_add or {},
                n_prog, prog_labels, show_ylabel=False, highlight=False,
                ylim=shared_ylim, ylabel=panel_ylabel,
            )
        elif len(case_scored) > 1:
            # No real additive baseline for this task (e.g. new-drug/new-gene
            # extrapolation to a never-profiled entity has no natural "sum of
            # known singles" baseline) -- fall back to a second case-study
            # method panel instead of leaving this slot blank, so every main
            # figure keeps the same four panels. Picks the
            # next-best-scoring method after whichever one is already shown
            # in the top-method panel.
            second_label, second_pat = next(
                ((l, p) for l, p, _ in case_scored if l != (main_case_entry[0] if main_case_entry else None)),
                case_scored[1][:2],
            )
            _render_one_case_panel(ax_add, second_label, second_pat, show_ylabel=False,
                                   highlight=False)
        else:
            ax_add.text(0.5, 0.5, "no data", ha="center", va="center",
                        transform=ax_add.transAxes, fontsize=8, color=NODATA_GREY)
            ax_add.set_title("Additive", fontsize=8)
            ax_add.axis("off")

        # PING (or the pinned main-case method) panel
        if main_case_entry:
            top_lbl, top_pat = main_case_entry
            _render_one_case_panel(ax_top, top_lbl, top_pat, show_ylabel=True,
                                   highlight=True)

        # timing, labels on its right
        draw_speed(ax_speed, methods, timings, inline=True,
                    display_label_overrides=display_label_overrides)
        finish_main_timing_panel(ax_speed)

        for ax in (ax_top, ax_add):
            ax.title.set_fontsize(MAIN_CASE_TITLE_SIZE)
        # Label in reading order, not creation order.
        label_axes([ax_scatter, ax_speed, ax_top, ax_add])

    else:
        # --- Supplemental: pack all panels into a flat slot sequence ---
        # slot 0 = additive (if header), then per-method panels, then timing.
        n_header_slots = 1 if has_header else 0
        total_slots = n_header_slots + n_case + (1 if has_timing else 0)
        total_rows = (total_slots + MAX_CASE_COLS - 1) // MAX_CASE_COLS
        panel_size = 2.8
        fig_w2 = MAX_CASE_COLS * panel_size + 0.4
        # Reserve enough height above panels so suptitle + panel method titles don't overlap.
        title_pad = 1.0  # inches above panel area for suptitle + axes title clearance
        fig_h = total_rows * panel_size + title_pad + 0.3
        top_frac = 1.0 - title_pad / fig_h
        fig = plt.figure(figsize=(fig_w2, fig_h), facecolor="white")
        fig.suptitle(title, fontsize=10, fontweight="bold", y=0.97)

        gs = GridSpec(total_rows, MAX_CASE_COLS, figure=fig,
                      hspace=0.45, wspace=0.25,
                      left=0.07, right=0.98, top=top_frac, bottom=0.05)

        # Slot 0: additive baseline
        ax_add = None
        if has_header:
            ax_add = fig.add_subplot(gs[0, 0])
            if additive_pat is not None:
                _render_one_case_panel(ax_add, "Additive", additive_pat,
                                        show_ylabel=False, highlight=False)
            elif r_ab_dim_matches:
                met_add = load_condition_metrics(
                    results_dir, ref_pat, case_study_id,
                    metrics_filename="additive_metrics_by_condition.csv",
                ) if ref_pat else None
                draw_method_panel(
                    ax_add, "Additive", observed, r_a + r_b, met_add or {},
                    n_prog, prog_labels, show_ylabel=False, highlight=False,
                    ylim=shared_ylim, ylabel=panel_ylabel,
                )
            else:
                ax_add.text(0.5, 0.5, "no data", ha="center", va="center",
                            transform=ax_add.transAxes, fontsize=8, color=NODATA_GREY)
                ax_add.set_title("Additive", fontsize=8)
                ax_add.axis("off")

        # Remaining slots: method panels, continuing from where header left off
        method_axes = []
        for i in range(n_case):
            slot = n_header_slots + i
            row, col = divmod(slot, MAX_CASE_COLS)
            method_axes.append(fig.add_subplot(gs[row, col]))
        _render_method_panels(method_axes)

        # Timing as next inline slot after methods
        if has_timing:
            slot = n_header_slots + n_case
            row, col = divmod(slot, MAX_CASE_COLS)
            ax_speed = fig.add_subplot(gs[row, col])
            draw_speed(ax_speed, methods, timings, inline=col > 0,
                        display_label_overrides=display_label_overrides)
            ax_speed.set_title("Wall-clock time (log scale)", fontsize=8)

        # Hide unused slots in the last row
        last_slot = total_slots - 1
        last_col_used = last_slot % MAX_CASE_COLS
        last_row = last_slot // MAX_CASE_COLS
        for col in range(last_col_used + 1, MAX_CASE_COLS):
            fig.add_subplot(gs[last_row, col]).set_visible(False)

        label_order = []
        if ax_add is not None:
            label_order.append(ax_add)
        label_order += method_axes
        if has_timing:
            label_order.append(ax_speed)
        label_axes(label_order)


    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, out_path)


# ---------------------------------------------------------------------------
# Per-benchmark entry points
# ---------------------------------------------------------------------------


def relabel_ping(kw: dict, old: str = "PING (EB)", new: str = "PING") -> dict:
    """Rename a method label throughout a build_figure keyword set (method list, per-label dicts, label-valued
    arguments). Used for the pair tasks with training doubles, where PING has one pair model (no EB/Moment variants)
    but the shared method lists and loaders key it as "PING (EB)"."""
    def ren(x):
        if isinstance(x, str):
            return new if x == old else x
        if isinstance(x, list):
            return [(ren(i[0]),) + tuple(i[1:]) if isinstance(i, tuple) else ren(i) for i in x]
        if isinstance(x, dict):
            return {(ren(k) if isinstance(k, str) else k): v for k, v in x.items()}
        return x
    return {k: ren(v) for k, v in kw.items()}


def build_figure_as_ping(old_label: str = "PING (EB)", **kw) -> None:
    """build_figure with PING's internal method label (used as a key by the loaders) shown as "PING"."""
    build_figure(**relabel_ping(kw, old=old_label))





# Display label (as used in NORMAN_METHODS) -> row label used in
# results/norman_combo_seen_stratified.csv.
NORMAN_PARTIALLY_SEEN_MODEL_KEYS: dict[str, str] = {
    "PING (EB)": "ping",
    "GEARS": "gears",
    "scFoundation-GEARS": "scfoundation_gears",
    "CIPHER": "cipher_raw",
    "CIPHER (pflog)": "cipher_pflog",
    "scGen": "scgen",
    "Additive": "additive",
    "SAMS-VAE": "samsvae",
    "Scouter": "scouter",
    "AttentionPert": "attentionpert",
    # Row labels of the all_pairs_pool group in the stratified CSV.
    "PING (Moment, all-pairs)":         "ping_moment_allpairs",
    "GEARS (all-pairs)":                "gears_allpairs",
}


def load_norman_partially_seen_summary(
    results_dir: Path, label: str, group: str = "combo_seen2", dataset: str = "norman",
) -> dict | None:
    """Mean cosine and RRMSE of a method on one stratum of results/<dataset>_combo_seen_stratified.csv (written by
    stratify_unseen_gene_combo_seen.py), averaged over seeds. The default stratum, combo_seen2, holds pairs whose two
    genes were each profiled alone in training: the genetic analogue of leave-one-combination-out."""
    csv_path = results_dir / f"{dataset}_combo_seen_stratified.csv"
    if not csv_path.exists():
        return None
    key = NORMAN_PARTIALLY_SEEN_MODEL_KEYS.get(label)
    if key is None:
        return None
    df = pd.read_csv(csv_path)
    sub = df[(df["model"] == key) & (df["group"] == group)]
    if sub.empty:
        return None
    return {
        "mean_cosine": float(sub["mean_cosine"].mean()),
        "mean_relative_residual_norm": float(sub["mean_relative_residual_norm"].mean()),
        "rrmse": float(sub["rrmse"].mean()) if "rrmse" in sub.columns else float("nan"),
    }




NORMAN_NEW_DRUG_METHODS: list[tuple[str, str]] = [
    ("PING (EB)",          "norman_ping_programs_logcp10k_pairmodel/seed{s}"),
    ("GEARS",              "norman_gears_local_geo/seed{s}/projected"),
    ("scFoundation-GEARS", "norman_scfoundation_gears_geo/seed{s}"),
    ("Scouter",            "norman_scouter_geo/seed{s}/projected"),
    ("AttentionPert",      "norman_attentionpert_hvg/seed{s}"),
]






# Pairs from singles only -- K562 CRISPRa. Every method is given every single-gene effect and predicts the held-out
# pairs. The PING variants share one result directory and are told apart by its variant/model/target columns and model-
# suffixed response files.
ALL_SINGLES_METHODS: list[tuple[str, str]] = [
    # PING's two variants without training pairs: "PING (Moment, all-pairs)" (unshrunk singles, moment-scaled) and "PING
    # (EB, all-pairs)" (EB-shrunk singles, unscaled).
    ("PING (EB, all-pairs)",             "norman_ping_programs_logcp10k_all_singles/seed{s}"),
    ("PING (Moment, all-pairs)",         "norman_ping_programs_logcp10k_all_singles/seed{s}"),
    # GEARS's projected directory (its summary.json carries elapsed_seconds).
    ("GEARS (all-pairs)",                "norman_gears_all_singles/seed{s}/projected"),
    # CIPHER and scGen are not refit for this setting: their per-gene calibration always uses every single-gene profile.
    # These directories are read for timing only; the case-study panels use ALL_SINGLES_CASE_DIR_OVERRIDES.
    ("CIPHER",         "norman_cipher_logcp10k/seed{s}"),
    ("CIPHER (pflog)", "norman_cipher_pflog_geo/seed{s}"),
    ("scGen",          "norman_scgen_logcp10k/seed{s}"),
    # "Additive": this pattern is read for timing only; its responses come from ALL_SINGLES_ADDITIVE_RESPONSE_PATTERN
    # via load_additive_all_singles_summary.
    ("Additive",       "norman_additive_baseline_geo/seed{s}"),
]
ALL_SINGLES_SEEDS = [1, 2, 3]

# Methods in ALL_SINGLES_METHODS scored via the canonical all_pairs_pool
# group (stratify_unseen_gene_combo_seen.py) rather than
# load_all_singles_summary's own test_pair-stratum read.
ALL_SINGLES_CARRYOVER_METHODS = {"CIPHER", "CIPHER (pflog)", "scGen", "GEARS (all-pairs)"}
# "GEARS (all-pairs)" is read from the all_pairs_pool group of the stratified CSV: its projected metrics summary has no
# "model"/"stratum" columns.

# Directories for the case-study panels only: ALL_SINGLES_METHODS points CIPHER and scGen at their gene-space
# directories (correct for timing), while the response panels read the projected ones. "CIPHER (pflog)" stays in gene
# space.
ALL_SINGLES_CASE_DIR_OVERRIDES = {
    "CIPHER": "norman_cipher_logcp10k/seed{s}/projected",
    "scGen":  "norman_scgen_logcp10k/seed{s}/projected",
}

# variant/model/target selectors into each PING variant's shared summary +
# by-condition CSVs. "PING (EB, all-pairs)" is scored in the "eb" target
# space (EB-shrunk single effects); "PING (Moment, all-pairs)" in "raw"
# (moment-scale correction is only ever applied to raw, never EB -- see
# ALL_SINGLES_METHODS's own comment).
ALL_SINGLES_PING_KEYS: dict[str, dict[str, str]] = {
    "PING (EB, all-pairs)":             {"variant": "naive_sum_eb",               "model": "naive_sum",            "target": "eb"},
    "PING (Moment, all-pairs)":         {"variant": "naive_sum_scaled",           "model": "naive_sum_scaled",     "target": "raw"},
}
ALL_SINGLES_PING_OBS = {
    "PING (EB, all-pairs)":             "observed_response_eb_naive_sum.csv",
    "PING (Moment, all-pairs)":         "observed_response_raw_naive_sum_scaled.csv",
}
# Panel C shows "PING (Moment, all-pairs)": moment scaling only rescales the additive sum, so it differs from the
# additive baseline in magnitude alone.
ALL_SINGLES_HIGHLIGHT = "PING (Moment, all-pairs)"

# The additive baseline's program-space-projected responses (panel A's dot and panel D).
ALL_SINGLES_ADDITIVE_RESPONSE_PATTERN = "norman_additive_all_singles/seed{s}/projected"


def load_additive_all_singles_summary(
    results_dir: Path, seeds: list[int] = ALL_SINGLES_SEEDS,
) -> Optional[dict]:
    """The additive baseline's mean cosine and RRMSE for pairs from singles only, computed from the observed and
    predicted responses in ALL_SINGLES_ADDITIVE_RESPONSE_PATTERN (that run writes no stratified summary). Computed per
    seed and then averaged, like every other point of the panel, not pooled over the seeds' stacked responses."""
    per_seed: list[dict] = []
    for s in seeds:
        base = results_dir / ALL_SINGLES_ADDITIVE_RESPONSE_PATTERN.format(s=s)
        obs_p, pred_p = base / "observed_response.csv", base / "predicted_response.csv"
        if not (obs_p.exists() and pred_p.exists()):
            continue
        obs = pd.read_csv(obs_p, index_col=0).to_numpy()
        pred = pd.read_csv(pred_p, index_col=0).to_numpy()
        per_seed.append({
            "mean_cosine": float(np.mean([cosine(obs[i], pred[i]) for i in range(len(obs))])),
            "rrmse": relative_residual_norm(obs, pred),
            "global_r2": global_r2(obs, pred),
        })
    if not per_seed:
        return None
    return {
        "mean_cosine": float(np.mean([r["mean_cosine"] for r in per_seed])),
        "rrmse": float(np.mean([r["rrmse"] for r in per_seed])),
        "global_r2": float(np.mean([r["global_r2"] for r in per_seed])),
    }


def load_all_singles_summary(
    results_dir: Path, label: str, pat: str,
    seeds: list[int] = ALL_SINGLES_SEEDS, stratum: str = "test_pair",
) -> Optional[dict]:
    """Mean cosine / RRMSE (3-seed mean) for one all-singles method, read
    from its prediction_metrics_summary.csv -- PING variants selected by
    variant/model/target, GEARS by model=='gears'. Both schemas carry an
    ``rrmse`` column already, so (unlike load_summary_row) no by-condition
    recomputation is needed."""
    rows = []
    for s in seeds:
        p = results_dir / pat.format(s=s) / "prediction_metrics_summary.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        if label in ALL_SINGLES_PING_KEYS:
            k = ALL_SINGLES_PING_KEYS[label]
            sub = df[(df["variant"] == k["variant"]) & (df["model"] == k["model"])
                     & (df["target"] == k["target"]) & (df["stratum"] == stratum)]
        else:
            sub = df[(df["model"] == "gears") & (df["stratum"] == stratum)]
        if sub.empty:
            continue
        r = sub.iloc[0]
        rows.append({
            "mean_cosine": float(r["mean_cosine"]),
            "rrmse": float(r["rrmse"]),
            "global_r2": float(r["global_r2"]) if "global_r2" in r and pd.notna(r["global_r2"]) else float("nan"),
        })
    if not rows:
        return None
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}




# K562 CRISPRi per-stratum figures, read from results/gse146194_combo_seen_stratified.csv
# (stratify_unseen_gene_combo_seen.py --dataset gse146194).
GSE146194_PARTIALLY_SEEN_MODEL_KEYS: dict[str, str] = {
    "PING (EB)":       "ping",
    "GEARS":           "gears",
    "CIPHER":          "cipher_raw",
    "CIPHER (pflog)":  "cipher_pflog",
    "scGen":           "scgen",
    "Additive":        "additive",
    "SAMS-VAE":        "samsvae",
    "Scouter":         "scouter",
    # Row labels of the all_pairs_pool group.
    "PING (EB, all-pairs)":             "ping_eb_allpairs",
    "PING (Moment, all-pairs)":         "ping_moment_allpairs",
    "GEARS (all-pairs)":                "gears_allpairs",
}


def load_gse146194_partially_seen_summary(results_dir: Path, label: str, group: str) -> Optional[dict]:
    """Mean cosine / relative residual norm / RRMSE for a method restricted
    to one stratum of results/gse146194_combo_seen_stratified.csv, averaged
    over the dataset's 3 seeds (7/10/15). Mirrors
    load_norman_partially_seen_summary exactly."""
    csv_path = results_dir / "gse146194_combo_seen_stratified.csv"
    if not csv_path.exists():
        return None
    key = GSE146194_PARTIALLY_SEEN_MODEL_KEYS.get(label)
    if key is None:
        return None
    df = pd.read_csv(csv_path)
    sub = df[(df["model"] == key) & (df["group"] == group)]
    if sub.empty:
        return None
    return {
        "mean_cosine": float(sub["mean_cosine"].mean()),
        "mean_relative_residual_norm": float(sub["mean_relative_residual_norm"].mean()),
        "rrmse": float(sub["rrmse"].mean()) if "rrmse" in sub.columns else float("nan"),
    }


GSE146194_UNSEEN_SINGLE_METHODS: list[tuple[str, str]] = [
    ("PING (EB)", "gse146194_ping_programs_logcp10k_pairmodel/seed{s}"),
    ("GEARS",     "gse146194_gears_local/seed{s}/projected"),
    ("Scouter",   "gse146194_scouter/seed{s}/projected"),
]








GSE146194_COMBO_SEEN1_METHODS: list[tuple[str, str]] = [
    ("PING (EB)",               "gse146194_ping_programs_logcp10k_pairmodel/seed{s}"),
    ("GEARS",                   "gse146194_gears_local/seed{s}/projected"),
    ("Scouter",                 "gse146194_scouter/seed{s}/projected"),
]




GSE146194_ALLSINGLES_METHODS: list[tuple[str, str]] = [
    ("PING (EB, all-pairs)",     "gse146194_all_singles/seed{s}"),
    ("PING (Moment, all-pairs)", "gse146194_all_singles/seed{s}"),
    ("GEARS (all-pairs)",        "gse146194_gears_all_singles/seed{s}/projected"),
    ("CIPHER",                   "gse146194_cipher_logcp10k/seed{s}"),
    ("CIPHER (pflog)",           "gse146194_cipher_pflog/seed{s}"),
    ("scGen",                    "gse146194_scgen/seed{s}"),
    # "Additive": see load_gse146194_additive_all_singles_summary.
    ("Additive",                 "gse146194_additive_baseline/seed{s}"),
]
GSE146194_ALLSINGLES_HIGHLIGHT = "PING (EB, all-pairs)"
# 3-seed mean: EB leads on both cosine (0.814 vs 0.804) and
# RRMSE (0.694 vs 0.735); RRMSE is the deciding metric.
GSE146194_ALLSINGLES_PING_KEYS: dict[str, dict[str, str]] = {
    "PING (EB, all-pairs)":     {"variant": "naive_sum_eb",     "model": "naive_sum",        "target": "eb"},
    "PING (Moment, all-pairs)": {"variant": "naive_sum_scaled", "model": "naive_sum_scaled", "target": "raw"},
}
GSE146194_ALLSINGLES_PING_OBS = {
    "PING (EB, all-pairs)":     "observed_response_eb_naive_sum.csv",
    "PING (Moment, all-pairs)": "observed_response_raw_naive_sum_scaled.csv",
}
GSE146194_ALLSINGLES_ADDITIVE_RESPONSE_PATTERN = "gse146194_additive_all_singles/seed{s}/projected"
GSE146194_ALLSINGLES_CASE_DIR_OVERRIDES = {
    "CIPHER": "gse146194_cipher_logcp10k/seed{s}/projected",
    "scGen":  "gse146194_scgen/seed{s}/projected",
}


def load_gse146194_additive_all_singles_summary(
    results_dir: Path, seeds: list[int] = GSE146194_SEEDS,
) -> Optional[dict]:
    """Additive baseline's own mean cosine / RRMSE for GSE146194's all-pairs
    setting panel-A dot, from the projected additive-all-singles response
    (project_gene_response_to_programs.py), restricted per seed to the
    all_pairs_pool pairs and averaged per-seed-then-across-seeds, matching
    every other dot in this panel."""
    # The projected additive directory also holds the disclosed "X+ctrl" singles (34-36 rows per seed), which
    # the additive sum predicts trivially; score only the all_pairs_pool test pairs PING's all-pairs rows use.
    per_seed: list[dict] = []
    for s in seeds:
        d = results_dir / GSE146194_ALLSINGLES_ADDITIVE_RESPONSE_PATTERN.format(s=s)
        pool_p = (results_dir / dict(GSE146194_ALLSINGLES_METHODS)["PING (Moment, all-pairs)"].format(s=s)
                  / GSE146194_ALLSINGLES_PING_OBS["PING (Moment, all-pairs)"])
        if not ((d / "observed_response.csv").exists() and pool_p.exists()):
            continue
        pool = pd.read_csv(pool_p, index_col=0).index
        obs = pd.read_csv(d / "observed_response.csv", index_col=0).loc[pool].to_numpy(dtype=float)
        pred = pd.read_csv(d / "predicted_response.csv", index_col=0).loc[pool].to_numpy(dtype=float)
        per_seed.append({"mean_cosine": float(np.mean([cosine(o, p) for o, p in zip(obs, pred)])),
                         "rrmse": float(relative_residual_norm(obs, pred))})
    if not per_seed:
        return None
    return {
        "mean_cosine": float(np.mean([r["mean_cosine"] for r in per_seed])),
        "rrmse": float(np.mean([r["rrmse"] for r in per_seed])),
    }




# Methods scored on combo_seen1 / combo_seen0 (PING (Moment), scGen, CIPHER and SAMS-VAE are scored on combo_seen2
# only).
NORMAN_NEW_DRUG_BC_METHODS: list[tuple[str, str]] = [
    m for m in NORMAN_METHODS
    if m[0] in ("PING (EB)", "GEARS", "scFoundation-GEARS", "Scouter", "AttentionPert")
]


def build_norman_new_drug_bc_panel(
    results_dir: Path, figures_dir: Path, group: str, group_label: str, out_name: str,
) -> Optional[pd.DataFrame]:
    """The figures for held-out pairs with one unseen gene (combo_seen1) or two (combo_seen0), in the standard 2x2
    layout. Neither has an additive baseline (an unseen gene has no training single effect to sum), so panel D shows
    the second-best case-study method.

    Returns the numbers the figure plots, one row per method.
    """
    methods = NORMAN_NEW_DRUG_BC_METHODS
    summaries: dict[str, dict] = {}
    for label, pat in methods:
        row = load_norman_partially_seen_summary(results_dir, label, group=group)
        if row:
            summaries[label] = row
    if not summaries:
        print(f"Norman new-drug {group_label}: no results found, skipping")
        return
    print(f"Norman new-drug {group_label}: loaded {len(summaries)}/{len(methods)} methods")

    timings: dict[str, float] = {}
    for label, pat in methods:
        t = load_timing(results_dir, pat, seeds=NORMAN_SEEDS)
        if t is not None:
            timings[label] = t

    # Defined here so _pick_case can use them for the rival method too.
    _bc_obs_overrides = {
        "PING (EB)": "observed_response_eb_go_two_stage_pair_model.csv",
    }
    _bc_pred_overrides = {
        "PING (EB)": "predicted_response_eb_go_two_stage_pair_model.csv",
    }

    def _pick_case() -> str:
        # Best go_two_stage/eb condition in this stratum that's also present in
        # every other loaded non-PING method's own observed_response.csv --
        # same pattern as build_norman_pairs_from_known_singles_doubles/_pick_norman_new_drug_case.
        ping_p = results_dir / "norman_ping_programs_logcp10k_pairmodel/seed1" / "prediction_metrics_by_condition.csv"
        if not ping_p.exists():
            return "AHR+KLF1"
        ping_df = pd.read_csv(ping_p)
        test = ping_df[
            (ping_df["model"] == "go_two_stage_pair_model")
            & (ping_df["target"] == "eb")
            & (ping_df["gears_subgroup"] == group)
        ]
        test = test.dropna(subset=["cosine_observed_predicted"])
        if test.empty:
            return "AHR+KLF1"
        for label, pat in methods:
            if label.startswith("PING"):
                continue
            obs_p = results_dir / pat.format(s=1) / "observed_response.csv"
            if not obs_p.exists():
                continue
            available = set(pd.read_csv(obs_p, index_col=0).index.astype(str))
            shared = test[test["condition_id"].isin(available)]
            if not shared.empty:
                test = shared
        # No additive baseline exists for this task, so build_figure puts the method with the highest mean cosine other
        # than PING in panel D; the picker needs to know that rival.
        rivals = [l for l, _ in methods if l != "PING (EB)" and l in summaries]
        if rivals:
            second_label = max(rivals, key=lambda l: summaries[l].get("mean_cosine", float("-inf")))
            second_pat = dict(methods)[second_label]
            second_dir = results_dir / second_pat.format(s=1)
            second_obs_p = second_dir / _bc_obs_overrides.get(second_label, "observed_response.csv")
            second_pred_p = second_dir / _bc_pred_overrides.get(second_label, "predicted_response.csv")
            if second_obs_p.exists() and second_pred_p.exists():
                second_obs = pd.read_csv(second_obs_p, index_col=0)
                second_pred = pd.read_csv(second_pred_p, index_col=0)
                return pick_case_favoring_ping(test, second_obs, second_pred, fallback="AHR+KLF1")
        return str(test.loc[test["cosine_observed_predicted"].idxmax(), "condition_id"])

    case_study_id = _pick_case()

    build_figure_as_ping(
        title=f"K562 CRISPRa screen — {group_label} ({case_study_id})",
        out_path=figures_dir / out_name,
        supplemental=False,
        n_best=3, n_worst=1,
        # No zoom inset; legend bottom-left.
        show_inset=False,
        legend_loc_override="lower left",
        methods=methods,
        summaries=summaries,
        timings=timings,
        case_study_id=case_study_id,
        results_dir=results_dir,
        case_study_obs_file="observed_response_eb_go_two_stage_pair_model.csv",
        case_study_pred_file="predicted_response_eb_go_two_stage_pair_model.csv",
        case_study_top_n_genes=30,
        case_study_seed=1,
        panel_ylabel="Program score Δ",
        highlighted_method="PING (EB)",
        # Only scFoundation-GEARS and AttentionPert are scored outside program space.
        dynamic_ylim_methods={"scFoundation-GEARS", "AttentionPert"},
        main_case_method="PING (EB)",
        # Kept log scale (see build_norman_single_from_unknown's kw dict for why).
        obs_filename_overrides=_bc_obs_overrides,
        pred_filename_overrides=_bc_pred_overrides,
        metrics_filter_overrides={
            "PING (EB)": {"model": "go_two_stage_pair_model", "target": "eb"},
        },
    )
    return summary_table(**relabel_ping({"summaries": summaries, "timings": timings}))






PBMC_DOSAGE_MAIN_MODELS: list[tuple[str, str]] = [
    ("Additive",              "additive_baseline"),
    ("D-SPIN",                "dspin_joint_fit_gamma"),
    ("PING",                  "pair_model"),
]
# NOTE on attribution: "D-SPIN" here is dspin_joint_fit_gamma (the beta-scaled reading), a
# faithful reproduction of D-SPIN's described procedure (one joint nonlinear
# curve_fit per program, exactly as their STAR Methods states) -- the only
# D-SPIN comparison in this codebase; see dosage_interaction.py's module
# docstring. D-SPIN's paper describes only this joint fit, so no decoupled
# (two-stage) variant belongs under a D-SPIN label.
# Additive is deliberately excluded here (not from PBMC_DOSAGE_MAIN_MODELS
# generally, just this timing panel): its cost is trivial vector arithmetic,
# effectively 0 seconds, which can't be shown on the shared log-scale axis
# draw_speed uses (log(0) is undefined) and isn't an interesting comparison
# point anyway -- the timing panel exists to contrast D-SPIN's and PING's
# actual fitting cost.
PBMC_DOSAGE_TIMING_MODELS: list[tuple[str, str]] = [
    ("D-SPIN",                "dspin_joint_fit"),
    ("PING",                  "pair_model"),
]
PBMC_DOSAGE_GROUPS: list[tuple[str, str]] = [
    ("dasatinib_halcinonide", "Dasatinib–Halcinonide"),
    ("motolimod_tacrolimus",  "Motolimod–Tacrolimus"),
    ("overall",               "Overall"),
]

DOSAGE_GRID_MARKERS = {
    "dasatinib_halcinonide": "o",
    "motolimod_tacrolimus":  "^",
    "overall":               "D",
}
DOSAGE_GRID_DISP = {
    "dasatinib_halcinonide": "Dasatinib–Halcinonide",
    "motolimod_tacrolimus":  "Motolimod–Tacrolimus",
    "overall":               "overall",
}
# These panels plot observed_response.csv against each model's
# *_predicted_response.csv -- the full program-space response, not a fitted
# interaction coefficient (the additive model has no interaction term).
DOSAGE_CASE_YLABEL = "Program score Δ"


def dosage_group_point(
    by_cond: pd.DataFrame, model_key: str, group_key: str,
) -> Optional[tuple[float, float]]:
    """(mean cosine, pooled RRMSE) for one model on one dose grid, or 'overall'.

    RRMSE is pooled as sqrt( sum_c ||resid_c||^2 / sum_c ||obs_c||^2 ) -- the
    same pooling load_summary_row uses for the other benchmarks -- computed
    fresh from prediction_metrics_by_condition.csv, since the dosage summary
    CSV predates the project-wide RRMSE rollout and only carries the older
    mean_relative_residual_norm. The observed norm is model-independent and is
    stored once, as additive_baseline_observed_norm."""
    sub = by_cond if group_key == "overall" else by_cond[by_cond["grid"] == group_key]
    cos_col = f"{model_key}_cosine_observed_predicted"
    res_col = f"{model_key}_residual_norm"
    if sub.empty or cos_col not in sub.columns or res_col not in sub.columns:
        return None
    rrmse = pooled_rrmse(sub["additive_baseline_observed_norm"], sub[res_col])
    if not np.isfinite(rrmse):
        return None
    return float(sub[cos_col].mean()), rrmse


def draw_dosage_scatter(
    ax: plt.Axes, models: list[tuple[str, str]], by_cond: pd.DataFrame,
) -> None:
    """Panel-A cosine-vs-RRMSE scatter for the dosage figures: one dot per
    (method, dose grid) plus an 'overall' anchor per method, linked by a faint
    line. Styled to match the canonical main figure's panel A (green direction
    arrows, cosine axis pinned to >= [0, 1]). A zoom inset covers every
    non-Additive result: the forced [0, 1] cosine axis pins Additive far out as
    an outlier and compresses the models that actually compete."""
    from matplotlib.lines import Line2D
    groups = [g for g, _ in PBMC_DOSAGE_GROUPS]
    plotted: list[tuple] = []  # (cos, rrmse, color, marker, s, alpha, zorder, is_overall, is_additive)
    for label, key in models:
        is_add = label == "Additive"
        color = ADDITIVE_SCATTER_GREY if is_add else METHOD_COLORS.get(label, FALLBACK_COLOR)
        pts = [(g, dosage_group_point(by_cond, key, g)) for g in groups]
        pts = [(g, xy) for g, xy in pts if xy is not None]
        if len(pts) > 1:
            ax.plot([xy[0] for _, xy in pts], [xy[1] for _, xy in pts],
                    color=color, lw=0.6, alpha=0.35, zorder=3)
        for g, (cos, rrmse) in pts:
            big = g == "overall"
            # Small markers, as in draw_scatter.
            spec = (cos, rrmse, color, DOSAGE_GRID_MARKERS[g],
                    35 if big else 22, 0.95 if big else 0.8, 6 if big else 5, big, is_add)
            ax.scatter(spec[0], spec[1], color=color, marker=spec[3], s=spec[4],
                       alpha=spec[5], edgecolors="white", linewidths=0.5, zorder=spec[6])
            plotted.append(spec)
    ax.axhline(0, color=ZERO_LINE, lw=0.5, ls="--")
    # RRMSE = 1 is the no-skill level, as in draw_scatter.
    ax.axhline(1, color=ZERO_LINE, lw=0.5, ls="--")
    xlab = ax.set_xlabel("Mean cosine similarity (direction)", fontsize=7)
    ylab = ax.set_ylabel("RRMSE (magnitude)", fontsize=7)
    ax.tick_params(labelsize=6.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    lo, hi = ax.get_xlim()
    ax.set_xlim(min(lo, 0.0), max(hi, 1.0))
    panelA_direction_arrows(ax, xlab, ylab)

    # Zoom inset spanning every non-Additive point (both dose grids + overall
    # for each competing method), when those are bunched relative to the
    # forced [0, 1] cosine axis.
    nonadd = [p for p in plotted if not p[8]]
    if len(nonadd) >= 2:
        cxs = [p[0] for p in nonadd]
        cys = [p[1] for p in nonadd]
        if (max(cxs) - min(cxs)) < 0.30:
            xr = max(max(cxs) - min(cxs), 1e-3)
            yr = max(max(cys) - min(cys), 1e-3)
            axins = ax.inset_axes([0.13, 0.12, 0.40, 0.36])
            axins.set_facecolor("white")
            for p in nonadd:
                axins.scatter(p[0], p[1], color=p[2], marker=p[3], s=p[4] * 1.3,
                              alpha=p[5], edgecolors="white", linewidths=0.5, zorder=p[6])
            # Same padding as draw_scatter.
            x_pad = max(0.35 * xr, 1.5e-2)
            y_pad = max(0.35 * yr, 0.02)
            axins.set_xlim(min(cxs) - x_pad, max(cxs) + x_pad)
            axins.set_ylim(min(cys) - y_pad, max(cys) + y_pad)
            axins.locator_params(axis="both", nbins=3)
            axins.tick_params(labelsize=5, length=2, pad=1)
            for s in axins.spines.values():
                s.set_edgecolor(IDENTITY_LINE)
                s.set_linewidth(0.6)
            _ind = ax.indicate_inset_zoom(axins, edgecolor=IDENTITY_LINE, lw=0.7, alpha=0.6)
            _conns = getattr(_ind, "connectors", None)
            if _conns is None and isinstance(_ind, (tuple, list)) and len(_ind) >= 2:
                _conns = _ind[1]
            if _conns is not None:
                for _i, _c in enumerate(_conns):
                    _c.set_visible(_i in (1, 2))

    method_handles = [
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=(ADDITIVE_SCATTER_GREY if l == "Additive"
                                else METHOD_COLORS.get(l, FALLBACK_COLOR)),
               markersize=5, label=l)
        for l, _ in models
    ]
    grid_handles = [
        Line2D([0], [0], marker=DOSAGE_GRID_MARKERS[g], color="w",
               markerfacecolor=MUTED_INK, markeredgecolor=MUTED_INK,
               markersize=5, label=DOSAGE_GRID_DISP[g])
        for g in groups
    ]
    spacer = Line2D([], [], linestyle="none", label=" ")
    # One legend, upper-left (the only reliably empty corner -- the outlier
    # methods sit mid/upper and the top contenders far right): method colours,
    # a blank row, then the dose-grid marker key.
    ax.legend(handles=method_handles + [spacer] + grid_handles,
              fontsize=5.5, framealpha=0.9, loc="upper left",
              handlelength=0.8, handletextpad=0.4, borderpad=0.5, labelspacing=0.3)


def dosage_response_row(
    ddir: Path, filename: str, condition_id: Optional[str],
) -> Optional[np.ndarray]:
    if condition_id is None:
        return None
    p = ddir / filename
    if not p.exists():
        return None
    df = pd.read_csv(p, index_col=0)
    if condition_id not in df.index:
        return None
    return df.loc[condition_id].to_numpy(dtype=float)


def dosage_case_metrics(
    by_cond: pd.DataFrame, model_key: str, condition_id: Optional[str],
) -> dict:
    if condition_id is None:
        return {}
    row = by_cond[by_cond["condition_id"] == condition_id]
    if row.empty:
        return {}
    r = row.iloc[0]
    return {
        "cosine":  float(r.get(f"{model_key}_cosine_observed_predicted", float("nan"))),
        "relnorm": float(r.get(f"{model_key}_relative_residual_norm", float("nan"))),
    }


def build_pbmc_dosage_2x2(
    ddir: Path,
    by_cond: pd.DataFrame,
    models: list[tuple[str, str]],
    timings: Optional[dict[str, float]],
    case_key: str,
    case_label: str,
    second_key: str,
    second_label: str,
    out_path: Path,
) -> None:
    """Main dosage figure: (A) cosine against RRMSE, one point per method and dose grid plus an overall point; (B)
    measured wall-clock fitting time (dosage_model_timing.csv); (C) PING's pair model on a held-out dose pair; (D) a
    second model on the same pair. Reads one directory with per-model column prefixes."""
    # Case-study condition: among the held-out dose pairs where the pinned
    # model does well (top ~40% by its own cosine), pick the one where the
    # panel-D comparison model most under-performs it on magnitude error, so
    # panel D is a real contrast rather than a near-duplicate. Falls back to
    # plain argmax cosine.
    ccol = f"{case_key}_cosine_observed_predicted"
    case_cond = None
    if ccol in by_cond.columns and by_cond[ccol].notna().any():
        cand = by_cond[by_cond[ccol].notna()].copy()
        gap_col = f"{second_key}_relative_residual_norm"
        case_rr = f"{case_key}_relative_residual_norm"
        if gap_col in cand.columns and case_rr in cand.columns:
            top = cand[cand[ccol] >= cand[ccol].quantile(0.6)]
            top = top if not top.empty else cand
            gap = top[gap_col] - top[case_rr]
            case_cond = str(top.loc[gap.idxmax(), "condition_id"])
        else:
            case_cond = str(cand.loc[cand[ccol].idxmax(), "condition_id"])

    obs = dosage_response_row(ddir, "observed_response.csv", case_cond)
    pred_c = dosage_response_row(ddir, f"{case_key}_predicted_response.csv", case_cond)
    pred_d = dosage_response_row(ddir, f"{second_key}_predicted_response.csv", case_cond)

    shared_ylim = None
    if obs is not None:
        allv = [obs] + [p for p in (pred_c, pred_d) if p is not None]
        arr = np.concatenate(allv)
        pad = 0.12 * max(float(arr.max() - arr.min()), 1e-6)
        shared_ylim = (float(arr.min() - pad), float(arr.max() + pad))

    n_prog = len(obs) if obs is not None else 30
    prog_labels = [f"P{i + 1:02d}" for i in range(n_prog)]

    fig, (ax_scatter, ax_speed, ax_c, ax_d) = main_figure_axes()
    draw_dosage_scatter(ax_scatter, models, by_cond)

    draw_speed(ax_speed, PBMC_DOSAGE_TIMING_MODELS, timings or {}, inline=True)
    finish_main_timing_panel(ax_speed)
    # Only two bars here -- pad the y-range so they don't balloon to fill the
    # whole panel the way draw_speed's fixed bar height does with few rows.
    ax_speed.margins(y=0.55)

    if obs is not None and pred_c is not None:
        draw_method_panel(
            ax_c, case_label, obs, pred_c,
            dosage_case_metrics(by_cond, case_key, case_cond),
            n_prog, prog_labels, show_ylabel=True, highlight=True,
            ylim=shared_ylim, ylabel=DOSAGE_CASE_YLABEL,
        )
    else:
        ax_c.text(0.5, 0.5, "no data", ha="center", va="center",
                  transform=ax_c.transAxes, fontsize=8, color=NODATA_GREY)
        ax_c.axis("off")

    if obs is not None and pred_d is not None:
        draw_method_panel(
            ax_d, second_label, obs, pred_d,
            dosage_case_metrics(by_cond, second_key, case_cond),
            n_prog, prog_labels, show_ylabel=False, highlight=False,
            ylim=shared_ylim, ylabel=DOSAGE_CASE_YLABEL,
        )
    else:
        ax_d.text(0.5, 0.5, "no data", ha="center", va="center",
                  transform=ax_d.transAxes, fontsize=8, color=NODATA_GREY)
        ax_d.axis("off")

    for ax in (ax_c, ax_d):
        ax.title.set_fontsize(MAIN_CASE_TITLE_SIZE)
    label_axes([ax_scatter, ax_speed, ax_c, ax_d])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, out_path)


def build_pbmc_dosage_comparison_grid(
    ddir: Path, by_cond: pd.DataFrame, out_path: Path,
) -> None:
    """Dosage supplemental figure: a 3 (dose regime) x 2 (drug combination) grid of observed against predicted, PING and
    D-SPIN overlaid. For each grid the held-out pairs with the lowest, a middle and the highest combined dose (log10
    of the product of the two doses) are shown."""
    ping_key, dspin_key = "pair_model", "dspin_joint_fit_gamma"
    ping_color = METHOD_COLORS.get("PING", FALLBACK_COLOR)
    dspin_color = METHOD_COLORS.get("D-SPIN", FALLBACK_COLOR)
    grids = [(g, disp) for g, disp in PBMC_DOSAGE_GROUPS if g != "overall"]
    regimes = ["low dose", "intermediate dose", "high dose"]

    fig, axes = plt.subplots(len(regimes), len(grids),
                             figsize=(3.5 * len(grids), 3.3 * len(regimes)),
                             facecolor="white")
    axes = np.atleast_2d(axes)
    fig.suptitle("PBMC drug-dosage: PING vs. D-SPIN by held-out dose regime",
                 fontsize=10, fontweight="bold")

    for c, (grid_key, grid_disp) in enumerate(grids):
        sub = by_cond[by_cond["grid"] == grid_key]
        if sub.empty:
            for r in range(len(regimes)):
                axes[r, c].axis("off")
            continue
        dose_mag = sub["first_dose"].astype(float) * sub["second_dose"].astype(float)
        log_mag = np.log10(dose_mag.to_numpy())
        idx = dose_mag.index.to_numpy()
        mid_target = float(np.median(log_mag))
        picks = [
            ("low dose",          sub.loc[idx[int(np.argmin(log_mag))]]),
            ("intermediate dose", sub.loc[idx[int(np.argmin(np.abs(log_mag - mid_target)))]]),
            ("high dose",         sub.loc[idx[int(np.argmax(log_mag))]]),
        ]
        for r, (regime, row) in enumerate(picks):
            ax = axes[r, c]
            cond = str(row["condition_id"])
            obs = dosage_response_row(ddir, "observed_response.csv", cond)
            pp = dosage_response_row(ddir, f"{ping_key}_predicted_response.csv", cond)
            dd = dosage_response_row(ddir, f"{dspin_key}_predicted_response.csv", cond)
            if obs is None or pp is None or dd is None:
                ax.text(0.5, 0.5, "no data", ha="center", va="center",
                        transform=ax.transAxes, fontsize=8, color=NODATA_GREY)
                ax.axis("off")
                continue
            arr = np.concatenate([obs, pp, dd])
            pad = 0.10 * max(float(arr.max() - arr.min()), 1e-6)
            lim = (float(arr.min() - pad), float(arr.max() + pad))
            ax.plot(lim, lim, color=IDENTITY_LINE, lw=0.8, ls="--", zorder=1)
            ax.scatter(obs, dd, color=dspin_color, s=20, alpha=0.8,
                       edgecolors="white", linewidths=0.3, zorder=3)
            ax.scatter(obs, pp, color=ping_color, s=20, alpha=0.8,
                       edgecolors="white", linewidths=0.3, zorder=4)
            ax.set_xlim(lim)
            ax.set_ylim(lim)

            mp = dosage_case_metrics(by_cond, ping_key, cond)
            md = dosage_case_metrics(by_cond, dspin_key, cond)
            d1, d2 = f"{float(row['first_dose']):g}", f"{float(row['second_dose']):g}"
            ax.set_title(f"{grid_disp} — {regime}\n"
                         f"{row['first_drug']} {d1} + {row['second_drug']} {d2}",
                         fontsize=7)
            ax.text(0.03, 0.97,
                    f"PING    cos {mp['cosine']:.3f}   rel.norm {mp['relnorm']:.2f}\n"
                    f"D-SPIN  cos {md['cosine']:.3f}   rel.norm {md['relnorm']:.2f}",
                    transform=ax.transAxes, fontsize=5.5, va="top", ha="left",
                    color=MUTED_INK,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white",
                              ec=GRID_GREY, lw=0.5))
            ax.set_xlabel(f"Observed {DOSAGE_CASE_YLABEL}", fontsize=7)
            if c == 0:
                ax.set_ylabel(f"Predicted {DOSAGE_CASE_YLABEL}", fontsize=7)
            ax.tick_params(labelsize=6.5)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(alpha=0.18)

    # Solid rectangle swatches (not Line2D markers, which do not render
    # in every viewer); a filled Rectangle is drawn by
    # every PDF engine. Same proxy style the bar-chart legends here use.
    fig.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, facecolor=ping_color, edgecolor="none",
                          label="PING"),
            plt.Rectangle((0, 0), 1, 1, facecolor=dspin_color, edgecolor="none",
                          label="D-SPIN"),
        ],
        loc="lower center", ncol=2, fontsize=8, frameon=False,
        bbox_to_anchor=(0.5, -0.01), handletextpad=0.5, columnspacing=1.8,
    )
    label_axes(list(axes.flat))
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, out_path)


# PBMC drug-pair interpretation (Results, "Drug: PING's Pair Model Describes Drug Saturation"). PING's pair model
# predicts a pair as c0 (delta_A + delta_B) + v_A + v_B, so each drug's change in combination is
# t_d = (c0 - 1) delta_d + v_d. Inputs (the `interpretation` workflow: benchmarks/interpretation/
# pair_model_interpretation.py on the unified ground truth, and ping-annotate): t_d fit on all pairs, the EB single
# effects, and per dataset the observed and leave-one-combination-out predicted departures from additivity; plus the
# basis annotation.
INTERP_DIR = Path("interpretation") / "pair_model"
INTERP_ANNOT = Path("interpretation") / "program_annotation" / "pbmc_drug_panel" / "program_annotations_loading.csv"
INTERP_SINGLES = Path("pbmc_ping_pair_model") / "single_drug_observed_response.csv"
INTERP_CASES = ("Dasatinib|Tacrolimus", "Forsythin|Naproxen Sodium")
INTERP_SUPP = (("pbmc", "PBMC"), ("k562_crispra", "K562 CRISPRa"), ("k562_crispri", "K562 CRISPRi"))


def interp_departures(results_dir: Path, ds: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = results_dir / INTERP_DIR
    obs = pd.read_csv(d / f"departures_observed_{ds}.csv", index_col=0)
    pred = pd.read_csv(d / f"departures_predicted_{ds}.csv", index_col=0).loc[obs.index, obs.columns]
    return obs, pred


def interp_cosines(d_obs: pd.DataFrame, d_pred: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Per pair: cosine of PING's predicted departure with the observed one, and the mean cosine when the
    observed departure is matched to every other pair's prediction (chance level; `null_mean` in the summary)."""
    o, p = d_obs.to_numpy(float), d_pred.to_numpy(float)
    on = o / np.linalg.norm(o, axis=1, keepdims=True)
    pn = p / np.linalg.norm(p, axis=1, keepdims=True)
    c = on @ pn.T
    own = np.diag(c).copy()
    null = (c.sum(axis=1) - own) / (len(own) - 1)
    return own, null


def draw_interp_cosine_panel(ax, own: np.ndarray, null: np.ndarray, title: str) -> None:
    order = np.argsort(own)
    x = np.arange(len(own))
    ax.scatter(x, null[order], s=9, color=ADD_GRAY, label="random other pair", zorder=2)
    ax.scatter(x, own[order], s=11, color=PING_RED, label="PING", zorder=3)
    ax.axhline(0, color=AXIS_GREY, lw=0.6)
    ax.set_xlabel("Held-out pair (ordered by PING)")
    ax.set_ylabel("Cosine, predicted vs observed\ndeparture from additivity")
    ax.set_ylim(-1.05, 1.05)
    ax.set_xticks([])
    ax.set_title(f"{title}: PING mean {own.mean():.2f}, random {null.mean():.2f}", fontsize=8, color=MUTED_INK)
    ax.legend(loc="lower right", fontsize=7)






PBMC_DOSAGE_SPARSE_MODELS: list[tuple[str, str]] = [
    ("Additive",              "additive_baseline"),
    ("D-SPIN",                "dspin_joint_fit_gamma"),
    ("PING",                  "pair_model"),
]


def build_pbmc_dosage_sparse_training(
    results_dir: Path, figures_dir: Path,
    loco_df: pd.DataFrame | None = None, by_cond: pd.DataFrame | None = None,
) -> None:
    """Accuracy against the number of training combinations (dosage_sparse_training_sweep.csv): D-SPIN's own ablation,
    extended to PING's pair model and to larger training sets. Two rows: mean cosine and pooled RRMSE; global R^2 is
    not plotted because D-SPIN's fit is unstable at small n. D-SPIN's own choice of single training combination (both
    drugs at their highest dose) is drawn as an unfilled marker.

    ``loco_df``, if given (the prediction_metrics_summary.csv frame of the leave-one-combination-out run), adds a
    point at n = (the grid's number of combinations - 1). Leaving one combination out is exactly the exhaustive sweep
    at that size, so those are the sweep's values there; the point has a dashed connector and its own marker. X
    positions are evenly spaced, not linear in n.
    """
    sweep_path = (
        results_dir / "pbmc_dosage_ping/seed0" / "dosage_interaction"
        / "dosage_sparse_training_sweep.csv"
    )
    if not sweep_path.exists():
        print("PBMC dosage sparse-training sweep: no results found, skipping")
        return
    df = pd.read_csv(sweep_path)
    has_rrmse = "rrmse" in df.columns

    grids = [(key, disp) for key, disp in PBMC_DOSAGE_GROUPS if key != "overall"]
    fig, axes = plt.subplots(2, len(grids), figsize=(8.6, 6.6), facecolor="white")
    fig.suptitle(
        "PBMC drug-dosage combination prediction: accuracy vs. training-set size",
        fontsize=10, fontweight="bold",
    )
    sizes_present = sorted(df["n_combo_train"].unique().tolist())
    x_pos = {n: i for i, n in enumerate(sizes_present)}
    x_full = len(sizes_present)

    def _loco_cosine(grid_key, key):
        if loco_df is None:
            return None
        r = loco_df[(loco_df["group"] == grid_key) & (loco_df["model"] == key)]
        if r.empty:
            return None
        row = r.iloc[0]
        return (float(row["mean_cosine"]),
                float(row["mean_cosine_ci_lower"]), float(row["mean_cosine_ci_upper"]))

    def _loco_rrmse(grid_key, key):
        # prediction_metrics_summary.csv has no pooled-RRMSE column, so take it
        # from the by-condition frame the same way the dosage 2x2 panel does.
        if by_cond is None:
            return None
        pt = dosage_group_point(by_cond, key, grid_key)
        return None if pt is None else (pt[1], None, None)

    def _plot_metric(ax, grid_key, mean_col, sat_col, loco_fn):
        sub_grid = df[df["grid"] == grid_key]
        n_combo_loco = None
        if loco_df is not None:
            loco_rows = loco_df[
                (loco_df["group"] == grid_key) & (loco_df["model"] == "additive_baseline")
            ]
            if not loco_rows.empty:
                n_combo_loco = int(loco_rows.iloc[0]["n_conditions"]) - 1

        for label, key in PBMC_DOSAGE_SPARSE_MODELS:
            sub = sub_grid[sub_grid["model"] == key].sort_values("n_combo_train")
            if sub.empty:
                continue
            color = METHOD_COLORS.get(label, FALLBACK_COLOR)
            xs = [x_pos[n] for n in sub["n_combo_train"]]
            means = sub[mean_col].to_numpy(dtype=float)
            lo = sub[f"{mean_col}_ci_lower"].fillna(sub[mean_col]).to_numpy(dtype=float)
            hi = sub[f"{mean_col}_ci_upper"].fillna(sub[mean_col]).to_numpy(dtype=float)
            ax.errorbar(
                xs, means, yerr=[means - lo, hi - means],
                color=color, marker="o", markersize=4, lw=1.2, capsize=2,
                label=label,
            )
            sat = sub[sub["n_combo_train"] == 1][sat_col]
            if not sat.empty and pd.notna(sat.iloc[0]):
                ax.scatter(
                    [x_pos[1]], [float(sat.iloc[0])], facecolors="none", edgecolors=color,
                    marker="*", s=90, linewidths=1.2, zorder=5,
                )
            if n_combo_loco is not None:
                lv = loco_fn(grid_key, key)
                if lv is not None:
                    val, clo, chi = lv
                    ax.plot([xs[-1], x_full], [means[-1], val], color=color, lw=1.0, ls="-")
                    if clo is not None and chi is not None:
                        ax.errorbar(
                            [x_full], [val], yerr=[[val - clo], [chi - val]],
                            color=color, marker="D", markersize=4, lw=0, capsize=2,
                            elinewidth=1.2, zorder=5,
                        )
                    else:
                        ax.plot([x_full], [val], color=color, marker="D", markersize=4,
                                lw=0, zorder=5)
        xticks = list(range(len(sizes_present))) + ([x_full] if n_combo_loco is not None else [])
        xticklabels = [str(n) for n in sizes_present] + (
            [f"{n_combo_loco}\n(full, LOCO)"] if n_combo_loco is not None else []
        )
        ax.set_xticks(xticks)
        ax.set_xticklabels(xticklabels)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=7)

    # Row 0: mean cosine
    for ax, (grid_key, grid_disp) in zip(axes[0], grids):
        _plot_metric(ax, grid_key, "mean_cosine", "saturating_dose_mean_cosine", _loco_cosine)
        ax.axhline(0, color=ZERO_LINE, lw=0.6, ls="-", zorder=0)
        ax.set_ylim(top=1.02)
        ax.set_title(grid_disp, fontsize=8.5)
        ax.set_xlabel("")
        ax.tick_params(labelbottom=False)
    axes[0][0].set_ylabel("Mean cosine similarity", fontsize=8)

    # Row 1: pooled RRMSE
    for ax, (grid_key, grid_disp) in zip(axes[1], grids):
        if has_rrmse:
            _plot_metric(ax, grid_key, "rrmse", "saturating_dose_rrmse", _loco_rrmse)
            # Linear axis capped at 3: D-SPIN's RRMSE at small n is orders of magnitude above the 0.3-1.0 band of the
            # other points.
            ax.set_ylim(0, 3)
        else:
            ax.text(0.5, 0.5, "RRMSE not available",
                    ha="center", va="center", transform=ax.transAxes,
                    fontsize=8, color=NODATA_GREY)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        ax.set_xlabel("Training combinations", fontsize=8)
    axes[1][0].set_ylabel("RRMSE (pooled)", fontsize=8)

    handles = [
        plt.Line2D([0], [0], color=METHOD_COLORS.get(label, FALLBACK_COLOR), marker="o", label=label)
        for label, _ in PBMC_DOSAGE_SPARSE_MODELS
    ]
    handles.append(
        plt.Line2D([0], [0], color="#555555", marker="*", linestyle="none",
                    markerfacecolor="none", markersize=10, label="Saturating dose (n=1)")
    )
    handles.append(
        plt.Line2D([0], [0], color="#555555", marker="D", markersize=5,
                    linestyle="-", label="Full data (LOCO, exhaustive)")
    )
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=7.5,
               bbox_to_anchor=(0.5, -0.02), frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    label_axes(list(axes.flat))
    out = figures_dir / "pbmc_dosage_sparse_training.pdf"
    save_figure(fig, out)




# Per-condition files for the strong/weak-effect stratification, mirroring
# PBMC_NEW_DRUG_SUMMARY_OVERRIDES but at per-condition (not summary) grain.
# All four methods share the plain schema (see PBMC_NEW_DRUG_METHODS note
# above); chemCPA/ARC/STATE/biolord's files mix singles+pairs, filtered below
# by prediction_role=="single".
PBMC_NEW_DRUG_STRATIFIED_FILES: dict[str, tuple[str, str]] = {
    "PING (EB)": ("prediction_metrics_by_condition.csv", "prediction_metrics_by_condition.csv"),
    "chemCPA": ("prediction_metrics_by_condition.csv", "prediction_metrics_by_condition.csv"),
    "biolord": ("prediction_metrics_by_condition.csv", "prediction_metrics_by_condition.csv"),
    "ARC/STATE": ("prediction_metrics_by_condition.csv", "prediction_metrics_by_condition.csv"),
}




# Pairs with held-out drugs. Methods label the split differently: PING by drug_seen_count (1 = one drug held out, 0 =
# both), the others by n_heldout_components (1, 2); hence the per-method (filename, group column, values).
PBMC_NEW_DRUG_BC_METHODS: list[tuple[str, str]] = [
    ("PING (EB)", "pbmc_ping_new_drug_cvc_unified/seed{s}"),
    ("chemCPA", "pbmc_chemcpa_new_drug_genespace/seed{s}/projected"),
    ("ARC/STATE", "pbmc_arc_state_new_drug_genespace/seed{s}/projected"),
    ("biolord", "pbmc_biolord_new_drug_genespace/seed{s}/projected"),
]
PBMC_NEW_DRUG_BC_SCHEMA: dict[str, tuple[str, str, int, int]] = {
    "PING (EB)": ("prediction_metrics_by_condition.csv", "drug_seen_count", 1, 0),
    "chemCPA": ("prediction_metrics_by_condition.csv", "n_heldout_components", 1, 2),
    "ARC/STATE": ("prediction_metrics_by_condition.csv", "n_heldout_components", 1, 2),
    "biolord": ("prediction_metrics_by_condition.csv", "n_heldout_components", 1, 2),
}


# Every method uses the plain observed/predicted file names.
PBMC_NEW_DRUG_BC_OBS_FILENAME_OVERRIDES: dict[str, str] = {}
PBMC_NEW_DRUG_BC_METRICS_FILENAME_OVERRIDES: dict[str, str] = {}


def build_pbmc_new_drug_bc_panel(
    results_dir: Path, figures_dir: Path, b_or_c: str, group_label: str, out_name: str,
) -> Optional[pd.DataFrame]:
    """The figures for held-out pairs with one held-out drug (b) or two (c), in the standard 2x2 layout; each method
    labels that split in its own way (see PBMC_NEW_DRUG_BC_METHODS). There is no separate additive baseline for these
    pairs, so panel D shows a second case-study method.

    b_or_c: "b" or "c".

    Returns the numbers the figure plots, one row per method.
    """
    per_method: dict[str, pd.DataFrame] = {}
    for label, pat in PBMC_NEW_DRUG_BC_METHODS:
        filename, group_col, b_val, c_val = PBMC_NEW_DRUG_BC_SCHEMA.get(
            label, ("prediction_metrics_by_condition.csv", "drug_seen_count", 1, 0)
        )
        seen_val = b_val if b_or_c == "b" else c_val
        frames = []
        for s in (0, 1, 2):
            p = results_dir / pat.format(s=s) / filename
            if not p.exists():
                continue
            df = pd.read_csv(p)
            df = df[df.get("prediction_role", "") == "pair"]
            df = df[pd.to_numeric(df[group_col], errors="coerce") == seen_val]
            if not df.empty:
                frames.append(df.assign(_seed=s))
        if frames:
            per_method[label] = pd.concat(frames, ignore_index=True)
    if not per_method:
        print(f"PBMC new-drug {group_label}: no results found, skipping")
        return
    methods = [(l, p) for l, p in PBMC_NEW_DRUG_BC_METHODS if l in per_method]
    print(f"PBMC new-drug {group_label}: loaded {len(methods)} method(s): {[l for l, _ in methods]}")

    summaries = {
        label: {
            "mean_cosine": float(per_method[label]["cosine_observed_predicted"].mean()),
            "rrmse": rrmse_over_seeds(per_method[label], seed_col="_seed"),
        }
        for label, _ in methods
    }

    timings: dict[str, float] = {}
    for label, pat in methods:
        t = load_timing(results_dir, pat, seeds=(0, 1, 2))
        if t is not None:
            timings[label] = t

    # Case-study condition: PING's own best-cosine row for this group
    # (seed 0), then translate to chemCPA/ARC/STATE's differently-formatted
    # condition_id for the SAME underlying pair via case_study_id_overrides
    # -- PING's own ID is "holdout:{sample_id}__pair" while chemCPA/ARC
    # STATE share "holdout:{heldout_drug}__pair:{sample_id}" (same
    # sample_id substring either way, since all three score against the
    # same underlying PBMC panel).
    case_study_id = None
    case_study_id_overrides: dict[str, str] = {}
    if "PING (EB)" in per_method:
        ping_df = per_method["PING (EB)"]
        # Seed 0 only: the case-study panels read seed 0, and the held-out-drug
        # label in the shared ID differs by seed (in C both drugs are held out).
        ping_df = ping_df[ping_df["_seed"] == 0].dropna(subset=["cosine_observed_predicted"])
        if not ping_df.empty:
            best = ping_df.loc[ping_df["cosine_observed_predicted"].idxmax()]
            case_study_id = str(best["condition_id"])
            sample_id = case_study_id.removeprefix("holdout:").removesuffix("__pair")
            heldout_drug = str(best["heldout_drug"])
            shared_id = f"holdout:{heldout_drug}__pair:{sample_id}"
            for label, _ in methods:
                if label != "PING (EB)":
                    case_study_id_overrides[label] = shared_id
    if case_study_id is None:
        # No PING data for this group: fall back to whichever method's own
        # best-scoring condition is available (only its own panel will
        # render real data, the rest will show "no data" gracefully).
        first_label, first_df = next(iter(per_method.items()))
        first_df = first_df.dropna(subset=["cosine_observed_predicted"])
        if not first_df.empty:
            case_study_id = str(first_df.loc[first_df["cosine_observed_predicted"].idxmax(), "condition_id"])

    obs_filename_overrides = dict(PBMC_NEW_DRUG_BC_OBS_FILENAME_OVERRIDES)
    metrics_filename_overrides = dict(PBMC_NEW_DRUG_BC_METRICS_FILENAME_OVERRIDES)

    build_figure_as_ping(
        title=f"PBMC new-drug holdout — {group_label}",
        out_path=figures_dir / out_name,
        supplemental=False,
        n_best=2, n_worst=1,
        methods=methods,
        summaries=summaries,
        timings=timings,
        case_study_id=case_study_id or "",
        results_dir=results_dir,
        show_drug_header=False,
        case_study_obs_file="observed_response.csv",
        case_study_pred_file="predicted_response.csv",
        highlighted_method="PING (EB)" if "PING (EB)" in per_method else None,
        main_case_method="PING (EB)" if "PING (EB)" in per_method else None,
        obs_filename_overrides=obs_filename_overrides,
        metrics_filename_overrides=metrics_filename_overrides,
        case_study_id_overrides=case_study_id_overrides,
        # PING's responses and the projected baselines' differ by an order of magnitude on this case study, so each
        # panel auto-scales.
        dynamic_panel_ylim=True,
    )
    return summary_table(**relabel_ping({"summaries": summaries, "timings": timings}))






# A strong-effect and a weak-effect held-out drug (seed 0), chosen to have a consistently large or small observed
# response norm in every method's own target.
PBMC_NEW_DRUG_CASE_STUDIES: list[tuple[str, str]] = [
    ("Strong-effect", "holdout:Loteprednol etabonate__single"),
    ("Weak-effect", "holdout:Forsythin__single"),
]
