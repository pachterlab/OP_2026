"""Command-line argument parsing for ping fit."""

from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fit ping, a pooled Gaussian graphical baseline, and emit D-SPIN-like "
            "network and response-vector tables."
        )
    )
    parser.add_argument("--input", required=True, help="Cell-by-program table: csv, tsv, or h5ad.")
    parser.add_argument(
        "--condition-col",
        default="condition",
        help="Column in the input table, or adata.obs column for h5ad, containing condition labels.",
    )
    parser.add_argument(
        "--batch-col",
        default=None,
        help="Optional batch column. If provided, relative responses use controls within each batch.",
    )
    parser.add_argument("--output-dir", required=True, help="Directory for output CSV/JSON files.")
    parser.add_argument(
        "--program-cols",
        default=None,
        help="Comma-separated program-score columns. Required for a csv/tsv input. For an h5ad input, optional: "
             "obs columns or var names to use as the programs.",
    )
    parser.add_argument(
        "--obsm-key",
        default=None,
        help="For h5ad inputs, use this adata.obsm matrix as the cell-by-program score matrix.",
    )
    parser.add_argument(
        "--input-layer",
        default="X",
        help="For h5ad matrix inputs, use adata.X or the named adata.layers entry.",
    )
    parser.add_argument(
        "--normalization",
        choices=("none", "pflog", "logcp10k"),
        default="none",
        help=(
            "Normalization applied to h5ad matrix inputs before gene-level or NMF scoring. "
            "'pflog' applies PFlog (shifted-CLR): center(log1p(4·α·x)) where α is the "
            "negative-binomial overdispersion estimated from the data (requires scclr); it is "
            "PING's intended normalization for raw counts. 'logcp10k' applies log1p(CP10K) per "
            "cell, the convention shared with the benchmarked baselines and used for the "
            "paper's reported comparisons. 'none' is for inputs that are already normalized."
        ),
    )
    parser.add_argument(
        "--n-programs",
        type=int,
        default=0,
        help=(
            "If >0 on an h5ad input, discover this many gene programs: every gene detected in at least as many cells "
            "as the median --nmf-balance-cols group holds is weighted by its variance above that of a typical gene at its expression level (zero unless it clears an "
            "expression-matched 5%% false-discovery test), and programs are disjoint non-negative gene sets fit "
            "on the centred, weighted expression. Needs raw counts for the weights: the --input-layer itself "
            "when --normalization is logcp10k/pflog, else adata.layers['counts']."
        ),
    )
    parser.add_argument(
        "--all-genes",
        action="store_true",
        help=(
            "For h5ad matrix inputs with --n-programs 0, use every feature in --input-layer "
            "as a program column, bypassing the 500-feature safety gate and --program-cols."
        ),
    )
    parser.add_argument(
        "--nmf-restarts",
        type=int,
        default=10,
        help="Random starts of the program fit; the one explaining the most variance is kept.",
    )
    parser.add_argument("--nmf-max-iter", type=int, default=500, help="Maximum iterations per start.")
    parser.add_argument("--nmf-seed", type=int, default=0, help="Random seed of the program fit's starts.")
    parser.add_argument(
        "--nmf-balance-cols",
        default=None,
        help="Comma-separated adata.obs columns (condition, cell type) whose joint groups are balanced in the "
             "program fit, which uses every cell: a cell of a group with n cells weighs 1/sqrt(n). Default: every "
             "cell weighs the same.",
    )
    parser.add_argument(
        "--top-genes-per-program",
        type=int,
        default=25,
        help="Number of high-loading genes written to gene_program_top_genes.csv.",
    )
    parser.add_argument(
        "--write-program-scores",
        action="store_true",
        help="For h5ad inputs, write cell-by-program scores to a comparison-ready h5ad file.",
    )
    parser.add_argument(
        "--program-scores-output",
        default=None,
        help="Optional path for --write-program-scores. Defaults to output-dir/program_scores.h5ad.",
    )
    parser.add_argument(
        "--force-refit-programs",
        action="store_true",
        help=(
            "Allow overwriting an existing program basis (gene_program_loadings.csv/gene_nmf_scale.csv in "
            "--output-dir) or an existing --program-scores-output h5ad. Refused by default: results already "
            "scored against the existing basis would silently stop matching it. Prefer writing to a new, "
            "version-bumped path over passing this flag."
        ),
    )
    parser.add_argument(
        "--program-names",
        default=None,
        help="Comma-separated names for columns in --obsm-key. Defaults to names stored in AnnData or P001...",
    )
    parser.add_argument(
        "--control-labels",
        default="",
        help="Comma-separated condition labels to average as controls for natural_parameter_response.csv.",
    )
    parser.add_argument(
        "--control-regex",
        default="",
        help="Optional regex selecting control condition labels, used in addition to --control-labels.",
    )
    parser.add_argument(
        "--min-cells",
        type=int,
        default=1,
        help="Minimum cells required for a condition to be retained.",
    )
    parser.add_argument(
        "--standardize",
        choices=("global", "none"),
        default="global",
        help="Globally z-score program columns before fitting, or leave values unchanged.",
    )
    parser.add_argument(
        "--network-data",
        choices=("cell-residuals", "condition-responses", "condition-means", "cell-total"),
        default="cell-residuals",
        help=(
            "Rows used to estimate the shared network precision Omega. cell-residuals (default) uses cells "
            "minus their condition mean, so Omega estimates the inverse of the pooled within-condition "
            "covariance -- the covariance that defines the Gaussian's natural parameters, which the "
            "canonical response (means @ Omega) and partial-correlation network are read in. "
            "condition-responses uses batch-matched control-relative condition means (the inverse "
            "covariance of responses across perturbations, a different object); condition-means and "
            "cell-total are also available. Omega (precision.csv) is the metric of the pair model and of the "
            "moment scale (ping predict --precision), which expect the cell-residuals estimate."
        ),
    )
    parser.add_argument(
        "--shrinkage",
        choices=("graphical-lasso-cv", "ledoit-wolf", "oas", "ridge", "none"),
        default="graphical-lasso-cv",
        help="Regularized Gaussian precision estimator for the shared network.",
    )
    parser.add_argument(
        "--glasso-cv-folds",
        type=int,
        default=5,
        help="Maximum cross-validation folds for --shrinkage graphical-lasso-cv.",
    )
    parser.add_argument(
        "--ridge",
        type=float,
        default=1e-6,
        help="Diagonal ridge added before inversion, scaled by the median covariance diagonal.",
    )
    parser.add_argument(
        "--drop-constant",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop program columns with zero or non-finite variance.",
    )
    return parser.parse_args()


def split_csv(value: str | None) -> list[str]:
    if value is None:
        return []
    return [part.strip() for part in value.split(",") if part.strip()]
