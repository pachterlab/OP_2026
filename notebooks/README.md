# Paper notebooks

These notebooks draw every benchmark figure of the paper and compute the numbers its tables and text quote. They read finished results only: nothing is trained here, and all seven run in about two minutes on a laptop.

| Notebook | Contents |
|---|---|
| [01_pbmc_drug_pairs.ipynb](01_pbmc_drug_pairs.ipynb) | PBMC drug panel: drug pairs |
| [02_pbmc_dosage.ipynb](02_pbmc_dosage.ipynb) | PBMC dosage grids |
| [03_pbmc_new_drug.ipynb](03_pbmc_new_drug.ipynb) | PBMC drug panel: new drugs |
| [05_k562_crispra.ipynb](05_k562_crispra.ipynb) | K562 CRISPRa screen |
| [06_k562_crispri.ipynb](06_k562_crispri.ipynb) | K562 CRISPRi screen |
| [07_pair_model_interpretation.ipynb](07_pair_model_interpretation.ipynb) | Reading the pair model |
| [08_programs_and_precision.ipynb](08_programs_and_precision.ipynb) | Number of programs and stability of the precision matrix |

## Running them

1. Install PING and the notebook dependencies from the repository root: `python -m pip install -e ".[notebooks]"`.
2. The results the notebooks read are in `results/` at the repository root. To use your own instead, produce them with the workflows in `workflows/reproduction_workflows.json` (see `docs/REPRODUCIBILITY.md`). A results tree elsewhere can be used by setting `PING_RESULTS_ROOT`.
3. Open a notebook in Jupyter and run it top to bottom, or execute all of them with `python scripts/run_paper_notebooks.py --results-root results`.

Figures are written as PDF under `figures/` (`PING_FIGURES_DIR` to change it) and shown in the notebook. `results/` holds exactly the result files the notebooks read; `scripts/make_results_bundle.py` packs that set from a full results tree.

The shared plotting and loading code is in `benchmarks/helpers/paper_figures.py` (imported as `pf`) and `benchmarks/helpers/paper_tables.py` (`pt`); `paper_setup.py` locates the results and figure directories.

Figure 1 is a schematic and reads no results: `python benchmarks/helpers/paper_overview_figure.py --output figures/shared/ping_overview.pdf` builds it with the SVG composer in `benchmarks/helpers/schematic.py` from the icons in `benchmarks/helpers/overview_icons/`, converting to PDF with Inkscape (`--inkscape PATH` if it is not on the `PATH`).

## Where each figure and table comes from

Numbers are those of the current manuscript.

| Paper item | File | Notebook |
|---|---|---|
| Figure 1 | `ping_overview.pdf` | `benchmarks/helpers/paper_overview_figure.py` (schematic) |
| Figure 2 | `pbmc_pairs_from_only_singles_main.pdf` | [01](01_pbmc_drug_pairs.ipynb) |
| Figure 3 | `norman_pairs_from_only_singles_main.pdf` | [05](05_k562_crispra.ipynb) |
| Figure 4 | `pbmc_pairs_from_known_singles_doubles_main.pdf` | [01](01_pbmc_drug_pairs.ipynb) |
| Figure 5 | `pbmc_dosage_main.pdf` | [02](02_pbmc_dosage.ipynb) |
| Figure 6 | `pbmc_pair_interpretation.pdf` | [07](07_pair_model_interpretation.ipynb) |
| Figure 7 | `norman_pairs_from_known_singles_doubles_main.pdf` | [05](05_k562_crispra.ipynb) |
| Figure 8 | `pbmc_single_from_unknown_stratified.pdf` | [03](03_pbmc_new_drug.ipynb) |
| Figure 9 | `pbmc_single_from_unknown_main.pdf` | [03](03_pbmc_new_drug.ipynb) |
| Figure 10 | `norman_single_from_unknown_main.pdf` | [05](05_k562_crispra.ipynb) |
| Figure 11 | `norman_single_from_unknown_stratified.pdf` | [05](05_k562_crispra.ipynb) |
| Figure 12 | `pbmc_pair_from_one_unknown.pdf` | [03](03_pbmc_new_drug.ipynb) |
| Figure 13 | `norman_pair_from_one_unknown.pdf` | [05](05_k562_crispra.ipynb) |
| Figure 14 | `pbmc_pair_from_two_unknown.pdf` | [03](03_pbmc_new_drug.ipynb) |
| Figure 15 | `norman_pair_from_two_unknown.pdf` | [05](05_k562_crispra.ipynb) |
| Table 3 | numbers | [02](02_pbmc_dosage.ipynb) |
| Table 4 | numbers | [03](03_pbmc_new_drug.ipynb) |
| Table 5 | numbers | [03](03_pbmc_new_drug.ipynb) |
| Supplemental Figure S1 | `nmf_rank_selection.pdf` | [08](08_programs_and_precision.ipynb) |
| Supplemental Figure S2 | `pbmc_pairs_from_only_singles_supplemental.pdf` | [01](01_pbmc_drug_pairs.ipynb) |
| Supplemental Figure S3 | `pbmc_pairs_from_known_singles_doubles_supplemental.pdf` | [01](01_pbmc_drug_pairs.ipynb) |
| Supplemental Figure S4 | `pbmc_pair_interpretation_supplemental.pdf` | [07](07_pair_model_interpretation.ipynb) |
| Supplemental Figure S5 | `norman_pairs_from_known_singles_doubles_supplemental.pdf` | [05](05_k562_crispra.ipynb) |
| Supplemental Figure S6 | `norman_pairs_from_only_singles_supplemental.pdf` | [05](05_k562_crispra.ipynb) |
| Supplemental Figure S7 | `norman_single_from_unknown_supplemental.pdf` | [05](05_k562_crispra.ipynb) |
| Supplemental Figure S8 | `pbmc_single_from_unknown_supplemental.pdf` | [03](03_pbmc_new_drug.ipynb) |
| Supplemental Figure S9 | `pbmc_single_from_unknown_casestudies.pdf` | [03](03_pbmc_new_drug.ipynb) |
| Supplemental Figure S10 | `supplemental_precision_sensitivity.pdf` | [08](08_programs_and_precision.ipynb) |
| Supplemental Figure S11 | `gse146194_pairs_from_only_singles_main.pdf` | [06](06_k562_crispri.ipynb) |
| Supplemental Figure S12 | `gse146194_pairs_from_known_singles_doubles_main.pdf` | [06](06_k562_crispri.ipynb) |
| Supplemental Figure S13 | `gse146194_single_from_unknown_main.pdf` | [06](06_k562_crispri.ipynb) |
| Supplemental Figure S14 | `gse146194_single_from_unknown_stratified.pdf` | [06](06_k562_crispri.ipynb) |
| Supplemental Figure S15 | `gse146194_pair_from_one_unknown.pdf` | [06](06_k562_crispri.ipynb) |
| Supplemental Figure S16 | `gse146194_pairs_from_known_singles_doubles_supplemental.pdf` | [06](06_k562_crispri.ipynb) |
| Supplemental Figure S17 | `gse146194_single_from_unknown_supplemental.pdf` | [06](06_k562_crispri.ipynb) |
| Supplemental Figure S18 | `gse146194_pairs_from_only_singles_supplemental.pdf` | [06](06_k562_crispri.ipynb) |
| Supplemental Figure S19 | `pbmc_dosage_supplemental.pdf` | [02](02_pbmc_dosage.ipynb) |
| Supplemental Figure S20 | `pbmc_dosage_sparse_training.pdf` | [02](02_pbmc_dosage.ipynb) |
| Supplemental Table S1 | numbers | [01](01_pbmc_drug_pairs.ipynb) |
| Supplemental Table S2 | numbers | [01](01_pbmc_drug_pairs.ipynb) |
| Supplemental Table S3 | numbers | [07](07_pair_model_interpretation.ipynb) |
| Supplemental Table S4 | numbers | [05](05_k562_crispra.ipynb) |
| Supplemental Table S5 | numbers | [02](02_pbmc_dosage.ipynb) |
| Supplemental Table S6 | numbers | [02](02_pbmc_dosage.ipynb) |
| Supplemental Table S7 | numbers | [05](05_k562_crispra.ipynb) |
| Supplemental Table S8 | numbers | [05](05_k562_crispra.ipynb) |
| Supplemental Table S9 | numbers | [05](05_k562_crispra.ipynb) |
| Supplemental Table S10 | numbers | [06](06_k562_crispri.ipynb) |
| Supplemental Table S11 | numbers | [06](06_k562_crispri.ipynb) |
| Supplemental Table S12 | numbers | [06](06_k562_crispri.ipynb) |
| Supplemental Table S13 | numbers | [06](06_k562_crispri.ipynb) |
| Supplemental Table S14 | numbers | [05](05_k562_crispra.ipynb) |
| Supplemental Table S16 | numbers | [07](07_pair_model_interpretation.ipynb) |

Not produced here: Tables 1 and 2 (the method and dataset overviews, written by hand). Supplemental Figure S10 is drawn by notebook 08 from the refits that the `precision-sensitivity` workflow writes.
