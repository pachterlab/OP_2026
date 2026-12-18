# PING

PING is a pooled Gaussian response model for single-cell perturbation data. It
fits condition-specific response means in a shared Gaussian program space and
uses standard covariance/precision estimators, empirical-Bayes response
shrinkage, and ridge/kernel-ridge prediction modules for downstream validation.

The repository has two parts: the `ping` package (`src/ping/`, installed with
`pip install -e .`), which is the method, and the code that reproduces the
paper's results (`benchmarks/`, driven by named workflows):

- `data_sources.json` declares raw external datasets, target paths, checksums
  where available, and source-specific download methods.
- `scripts/download_data.py` downloads or verifies raw inputs.
- `scripts/prepare_data.py` prepares derived AnnData inputs.
- `workflows/reproduction_workflows.json` defines every reported result -- PING
  and every baseline -- as named workflows of steps.
- `scripts/reproduce_results.py` runs those workflows and records how each step
  was run (`<results-root>/_workflow_provenance/`).

## Quick Start

Install the core Python dependencies (Python 3.10 or newer):

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -U pip
python -m pip install -e .
```

List available raw datasets:

```bash
python3 scripts/download_data.py list
```

Download and verify the D-SPIN PBMC raw inputs:

```bash
python3 scripts/download_data.py download dspin
python3 scripts/download_data.py verify dspin
```

Prepare the PBMC drug-pair panel input:

```bash
python3 scripts/prepare_data.py run pbmc-drug-panel-cd3
```

List reproducible validation workflows:

```bash
python3 scripts/reproduce_results.py list
```

Run a named workflow:

```bash
python3 scripts/reproduce_results.py --results-root results run pbmc-drug-pairs-ping
```

The console scripts installed by `pip install -e .` expose the core model:

```bash
ping-fit --help        # fit the pooled Gaussian model (optionally discovering NMF programs)
ping-predict --help    # pair, dosage, new-drug and genetic prediction modes
ping-nmf-rank --help   # rank selection for the program basis (scree with D-SPIN's BIC, cophenetic)
ping-annotate --help   # label programs with curated gene sets (Hallmark, GO:BP GMT files)
```

## Repository Layout

Core package (`src/ping/`):

- `src/ping/fit/`: PING pooled Gaussian model, network outputs, response
  coordinates and empirical-Bayes shrinkage.
- `src/ping/predict/`: prediction on PING response coordinates -- the
  `ping-predict` modes `interaction-pairs` (pair model), `dosage-interaction`
  (pair model on dosage grids, against D-SPIN's joint fit) and
  `new-drug-descriptor` (descriptor kernel ridge), plus the shared response,
  empirical-Bayes, moment-scale, kernel and reporting helpers the benchmark
  scripts import.
- `src/ping/predict/pair_model.py`: the pair model shared by drug and gene
  pairs (and dosage grids, with a log-dose entity kernel).
- `src/ping/interpretability.py`, `src/ping/annotate.py`: program annotation
  with curated gene sets, on-target alignment, interaction coefficients.
- `src/ping/nmf_rank.py`: program-basis rank selection.
- `src/ping/metrics.py`: shared cosine/Pearson/relative-residual-norm/R² metrics,
  including cosine and norm in the model's precision metric.

Data and reproducibility entry points (`scripts/`):

- `scripts/download_data.py`: downloader/verifier for raw inputs.
- `scripts/prepare_data.py`: derived-input preparation runner.
- `scripts/reproduce_results.py`: named-workflow runner.
- `scripts/benchmark_runner_utils.py`, `scripts/sparse_utils.py`: helpers shared by the
  benchmark scripts (run bookkeeping, sparse-matrix normalization).

Benchmark scripts (`benchmarks/`):

- `benchmarks/pbmc/`: PBMC drug panel (dosage, all-pairs/LOCO, new-drug).
- `benchmarks/norman/`: Norman et al. (K562 CRISPRa screen, GSE133344) benchmark scripts.
- `benchmarks/gse146194/`: Replogle et al. (K562 CRISPRi screen) benchmark scripts.
- `benchmarks/interpretation/`: the paper's interpretation analyses (pair-model
  interpretation, departures and estimated hyperparameters, and the co-variation of
  programs between cells and across perturbation responses).
- `benchmarks/setup/`: shared environment/compatibility-patch scripts.
- `benchmarks/helpers/drug_pair_*.py`: drug-pair implementations behind the PBMC wrappers
  (PING (EB), PING (Moment), the pair-model LOCO, and each baseline).
- `benchmarks/helpers/build_unified_responses.py`, `benchmarks/helpers/canonical_observed.py`,
  `benchmarks/helpers/rescore_against_canonical.py`, `benchmarks/helpers/project_gene_response_to_programs.py`:
  one ground truth per task, and projection of gene-space baselines into program space.
- `notebooks/`: one notebook per part of the paper; together they draw every benchmark figure and compute the
  numbers the tables and text quote, from finished results (`notebooks/README.md` maps each figure and table to
  its notebook). `scripts/run_paper_notebooks.py` executes them all.
- `results/`: the finished result files the notebooks read (predictions, metrics and summaries of every
  reported run), so the figures and numbers can be regenerated without rerunning any workflow.
- `benchmarks/helpers/paper_figures.py`, `benchmarks/helpers/paper_tables.py`: the plotting, loading and table helpers the
  notebooks share.
- `benchmarks/helpers/drug_pair_*.py`, `benchmarks/helpers/project_gene_response_to_programs.py`,
  `benchmarks/helpers/build_unified_responses.py`: shared cross-dataset scoring, ground
  truth and gene-to-program-space projection helpers.

Repository root:

- `data_sources.json`: raw-data manifest (PBMC only -- see
  `docs/REPRODUCIBILITY.md` for the genetic/drug-combination datasets, which
  build from a manually-downloaded raw GEO deposit instead).
- `workflows/reproduction_workflows.json`: named workflows and commands.
- `data/README.md`: notes on raw and derived data products.

## Data Policy

Raw and derived data are not committed to this repository. The root
`.gitignore` excludes h5ad/hdf5 matrices, virtual environments, and external
tools downloaded under `external/`. The repository holds code, docs,
manifests, workflow definitions, and in `results/` the result files the paper
notebooks read; users can recreate the data products and the results through
`download_data.py`, `prepare_data.py`, and `reproduce_results.py`.

Large downloads can be placed outside the repo by passing `--data-root`, for
example:

```bash
python3 scripts/download_data.py --data-root ~/data/ping download dspin
python3 scripts/prepare_data.py --data-root ~/data/ping run pbmc-drug-panel-cd3
python3 scripts/reproduce_results.py --data-root ~/data/ping --results-root results run pbmc-drug-pairs-ping
```

## Main Workflows

PING itself needs only the install above. The baseline methods each run in their own conda environment: `setup_server.sh` and `setup_baselines.sh` create them and clone the external code (see `docs/REPRODUCIBILITY.md`).

Every reported result is a workflow step; `docs/REPRODUCIBILITY.md` lists the
workflows in the order to run them. Per dataset there is a PING workflow
(`norman-genetic-perturbation`, `gse146194-genetic-perturbation`,
`pbmc-drug-pairs-ping`, `pbmc-dosage-ping`, `pbmc-new-drug-ping`), a baselines workflow and a baseline-scoring
workflow (`<dataset>-baselines`, `<dataset>-baselines-scoring`); then
`norman-pflog-comparison`, `nmf-rank-selection`, `interpretation` and
`paper-tables-and-figures`.

Use `--dry-run` before launching heavy jobs:

```bash
python3 scripts/reproduce_results.py --results-root results run pbmc-new-drug-ping --dry-run
```

Use `--rerun` to force regeneration when outputs already exist.

The genetic workflows build their input from each dataset's raw GEO deposit
(GSE133344 and GSE146194) via a dedicated `prepare_geo_*_data.py` script, which
is not wired into `download_data.py`'s manifest -- see `docs/REPRODUCIBILITY.md`
for the manual raw-download step this requires.
