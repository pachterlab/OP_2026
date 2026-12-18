"""Command-line argument parsing for ping predict."""

from __future__ import annotations

import argparse

from ping.predict.ridge import DEFAULT_ALPHAS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fit or evaluate statistically defined prediction models on PING response "
            "coordinates. The PING pooled Gaussian fit itself is not rerun."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_response_variance(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--response-variance",
            required=True,
            help=(
                "Condition-by-program CSV of each --responses row's variance, the pair model's measurement "
                "noise: ping-fit's control_relative_response_variance.csv for control_relative_response.csv, "
                "control_relative_response_eb_variance.csv for control_relative_response_eb.csv."
            ),
        )

    def add_precision(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--precision",
            required=True,
            help=(
                "Program-by-program precision matrix CSV in the coordinates of --responses (ping-fit's "
                "precision.csv, estimated by default from within-condition cell residuals): the metric of the "
                "pair model."
            ),
        )

    dosage_interaction = subparsers.add_parser(
        "dosage-interaction",
        help=(
            "Predict two-drug dosage-combination responses with PING's pair model "
            "(each drug at each dose one perturbation, corrections correlated "
            "across doses), against D-SPIN's joint dose-response fit and the "
            "additive sum, by leave-one-combination-out."
        ),
    )
    dosage_interaction.add_argument("--responses", required=True, help="Condition-by-program PING response CSV.")
    dosage_interaction.add_argument(
        "--precision",
        required=True,
        help=(
            "Program-by-program Gaussian precision matrix CSV from ping.fit "
            "(precision.csv, cell-residual network): the pair model's metric."
        ),
    )
    add_response_variance(dosage_interaction)
    dosage_interaction.add_argument("--output-dir", required=True)
    dosage_interaction.add_argument("--method-label", default="PING dosage pair model")
    dosage_interaction.add_argument("--top-n", type=int, default=10, help="Residual programs to report per prediction.")
    dosage_interaction.add_argument(
        "--sparse-training-sizes",
        default=None,
        help=(
            "Optional comma-separated list of combo-condition training-set "
            "sizes (e.g. '0,1,3') to sweep, matching D-SPIN's own ablation "
            "(paper Fig. 7H: accuracy vs. number of combo conditions used "
            "for training) -- distinct from this command's main "
            "leave-one-combination-out evaluation, which always trains on "
            "all-but-one combo (a much more data-rich regime than the "
            "paper's headline 'how few combos suffice' claim). Covers the "
            "additive baseline, D-SPIN and PING's pair model. Written to "
            "dosage_sparse_training_sweep.csv. Disabled (no extra work) when "
            "omitted. Every individual random-subset draw is checkpointed to "
            "dosage_sparse_training_draws.csv as it completes (the "
            "joint-fit model's curve_fit calls make this sweep slow on real "
            "data -- hours, not minutes), so an interrupted run resumes from "
            "its last completed draw on rerun. Delete that checkpoint file "
            "manually to force a fully fresh sweep (e.g. after changing "
            "--sparse-training-repeats or the input data)."
        ),
    )
    dosage_interaction.add_argument(
        "--sparse-training-repeats",
        type=int,
        default=20,
        help=(
            "Random combo-subset draws per --sparse-training-sizes entry "
            "(pooled into one bootstrap rather than trusting a single draw). "
            "Ignored for size 0 (no subset to draw)."
        ),
    )
    dosage_interaction.add_argument(
        "--sparse-training-seed",
        type=int,
        default=0,
        help="RNG seed for --sparse-training-sizes subset draws.",
    )
    dosage_interaction.add_argument(
        "--sparse-training-jobs",
        type=int,
        default=1,
        help=(
            "Worker processes for D-SPIN's draws in the --sparse-training-sizes sweep (each single-threaded). "
            "The draws and their fits are the same as with 1; the leave-one-combination-out timings are "
            "always measured serially."
        ),
    )
    dosage_interaction.add_argument(
        "--grid-spec",
        action="append",
        default=None,
        dest="grid_specs",
        metavar="FIRST_DRUG,SECOND_DRUG,LABEL_TEMPLATE",
        help=(
            "Dosage grid specification as 'FirstDrug,SecondDrug,LABEL_TEMPLATE', where "
            "LABEL_TEMPLATE is a condition-label pattern with {first} and {second} as "
            "dose placeholders (e.g. 'DrugA,DrugB,DrugA_{first}_DrugB_{second}_CD3'). "
            "Repeat this flag to define multiple grids. "
            "When omitted, uses built-in grids for Dasatinib/Halcinonide and Motolimod/Tacrolimus."
        ),
    )

    interaction = subparsers.add_parser(
        "interaction-pairs",
        help=(
            "Predict two-drug responses with PING's pair model: a shared retention "
            "of the summed single effects plus a per-drug correction."
        ),
    )
    interaction.add_argument("--responses", required=True, help="Condition-by-program PING response CSV.")
    add_precision(interaction)
    add_response_variance(interaction)
    interaction.add_argument("--output-dir", required=True)
    interaction.add_argument(
        "--panel-h5ad",
        default=None,
        help=(
            "AnnData file whose obs contains sample_id, panel_role, drug_a, drug_b, "
            "drug_category_a, and drug_category_b."
        ),
    )
    interaction.add_argument(
        "--pair-metadata",
        default=None,
        help=(
            "Optional CSV metadata with sample_id, panel_role, drug_a, drug_b, "
            "drug_category_a, and drug_category_b. Used instead of --panel-h5ad."
        ),
    )
    interaction.add_argument("--method-label", default="PING pair interaction prediction")
    interaction.add_argument(
        "--cv",
        choices=("leave-one-combination-out", "leave-one-pair-out", "fit-all"),
        default="leave-one-combination-out",
        help=(
            "Use leave-one-combination-out predictions for honest evaluation, "
            "leave out one sample row at a time, or fit all pairs for descriptive "
            "fitted interaction effects."
        ),
    )
    interaction.add_argument("--top-n", type=int, default=10, help="Programs to report per pair.")

    descriptor = subparsers.add_parser(
        "new-drug-descriptor",
        help=(
            "Predict PING responses for held-out or prospective drugs from "
            "drug descriptors by kernel ridge regression."
        ),
    )
    descriptor.add_argument("--responses", required=True, help="Condition-by-program PING response CSV.")
    add_precision(descriptor)
    add_response_variance(descriptor)
    descriptor.add_argument(
        "--descriptors",
        required=True,
        help="Drug-by-feature descriptor CSV, for example RDKit Morgan fingerprints indexed by drug name.",
    )
    descriptor.add_argument("--output-dir", required=True)
    descriptor.add_argument(
        "--panel-h5ad",
        default=None,
        help=(
            "AnnData file whose obs contains sample_id, panel_role, drug_a, drug_b, "
            "drug_category_a, and drug_category_b."
        ),
    )
    descriptor.add_argument(
        "--pair-metadata",
        default=None,
        help=(
            "Optional CSV metadata with sample_id, panel_role, drug_a, drug_b, "
            "drug_category_a, and drug_category_b. Used instead of --panel-h5ad."
        ),
    )
    descriptor.add_argument("--method-label", default="PING descriptor new-drug prediction")
    descriptor.add_argument(
        "--cv",
        choices=("leave-one-drug-out", "fit-all"),
        default="leave-one-drug-out",
        help=(
            "leave-one-drug-out evaluates observed drugs as unseen; fit-all trains "
            "on all observed drugs and predicts descriptor rows named by --predict-drugs."
        ),
    )
    descriptor.add_argument(
        "--single-lodo-mode",
        choices=("refit", "gcv-full"),
        default="refit",
        help=(
            "leave-one-drug-out only: refit the single-drug descriptor model per held-out drug, "
            "or select alpha once by GCV and compute analytic leave-one-out predictions. "
            "The latter is the scalable full-panel option."
        ),
    )
    descriptor.add_argument(
        "--kernel",
        choices=("linear", "cosine", "tanimoto"),
        default="tanimoto",
        help="Positive semidefinite kernel on drug descriptors.",
    )
    descriptor.add_argument(
        "--response-center",
        choices=("cv", "train-mean", "none"),
        default="cv",
        help=(
            "Centre subtracted from training responses before kernel ridge fitting (and added back to "
            "predictions): the training mean, none (zero), or cv (default) = whichever of the two has the "
            "lower leave-one-out squared error on the training rows."
        ),
    )
    descriptor.add_argument(
        "--alphas",
        default=DEFAULT_ALPHAS,
        help="Comma-separated kernel ridge penalties selected by generalized cross-validation.",
    )
    descriptor.add_argument(
        "--predict-drugs",
        default="",
        help=(
            "fit-all only: comma-separated descriptor drug names to predict. "
            "When omitted, descriptor rows absent from observed single-drug responses are predicted."
        ),
    )
    descriptor.add_argument(
        "--predict-pairs-with",
        default="all",
        help="fit-all only: all, none, or comma-separated observed partner drugs for prospective pair predictions.",
    )
    descriptor.add_argument("--top-n", type=int, default=10, help="Residual programs to report per prediction.")

    return parser.parse_args()
