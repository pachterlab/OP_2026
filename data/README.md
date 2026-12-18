# D-SPIN paper data

Raw downloads are declared in `../data_sources.json` and fetched with
`../scripts/download_data.py`. This file records dataset notes and derived
products.

Examples:

```bash
python3 scripts/download_data.py list
python3 scripts/download_data.py download dspin
python3 scripts/download_data.py verify dspin
```

Downloaded from the CaltechDATA record for the D-SPIN paper:

https://data.caltech.edu/records/2cjss-wgh69

## Files

| file | size | md5 | AnnData shape |
| --- | ---: | --- | --- |
| `dosage_combination_raw_counts.h5ad` | 737M | `3aedeecc18b8acb54c7a97ffc3943ef7` | 173,412 cells x 32,738 genes |
| `drug_profiling_raw_counts.h5ad` | 5.2G | `096962832d8dab9b863722bf20e935ed` | 1,097,341 cells x 21,145 genes |

Both files are raw-count AnnData objects. The main condition column is
`obs["sample_id"]`; controls in these files are labeled with the `CONTROL`
prefix. The downloaded files should be treated as immutable inputs; derived
`.h5ad` files are created by `scripts/prepare_data.py` and the steps of
`workflows/reproduction_workflows.json`.

## PBMC Derived Validation Inputs

`pbmc_drug_panel_cd3.h5ad` is generated from
`drug_profiling_raw_counts.h5ad` by
`benchmarks/pbmc/prepare_pbmc_drug_panel.py`
(`python3 scripts/prepare_data.py run pbmc-drug-panel-cd3`). It contains the
D-SPIN-paper CD3 drug panel subset used for the drug-pair benchmarks. The
companion `pbmc_drug_panel_cd3.samples.csv` and
`pbmc_drug_panel_cd3.summary.json` record sample counts and preparation
settings.

The program-score AnnData fitted on this panel by the `pbmc-drug-pairs-ping`
workflow is `pbmc_drug_panel_ping_program_scores.h5ad`.
