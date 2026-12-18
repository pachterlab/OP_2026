"""Guard: the public import surface of ping.fit / ping.predict must stay stable.

Every name below is imported from the top-level module somewhere across the
benchmarks, scripts, or tests -- in particular by the scripts the reproduction
workflows run. This test freezes that contract so a dropped re-export fails loudly
here instead of silently breaking a benchmark or workflow.

If a name is intentionally added or removed, update the frozen list in the same commit
that changes the public API.
"""

from __future__ import annotations

import importlib

import pytest

# Measured from `from ping.fit import ...` / `from ping.predict import ...` across
# src/, benchmarks/, scripts/, and tests/.
FIT_PUBLIC_API = [
    "add_ridge",
    "cell_residual_precision",
    "batch_control_rows",
    "control_relative_rows",
    "compute_gene_program_scores",
    "discover_gene_programs",
    "estimate_precision",
    "graphical_lasso_precision",
    "h5ad_matrix",
    "main",
    "gene_program_weights",
    "normal_normal_eb_relative_effects",
    "normalize_matrix",
    "partial_correlation",
    "project_program_scores",
    "project_response_to_programs",
    "read_program_basis",
    "refuse_to_overwrite_program_output",
    "stable_inverse",
    "symmetric_psd_square_root",
    "write_gene_program_outputs",
]

PREDICT_PUBLIC_API = [
    "apply_canonical_observed",
    "build_condition_index",
    "build_control_lookup",
    "build_gene_kernel_from_go",
    "build_genetic_design",
    "build_observed_pair_responses",
    "cell_matched_response",
    "compute_eb_drug_effects",
    "condition_summaries",
    "cosine",
    "descriptor_kernel",
    "expected_matched_response",
    "expected_matched_responses",
    "fit_entity_kernel_ridge_extrapolation",
    "fit_kernel_ridge_gcv",
    "fit_pair_model",
    "global_r2",
    "kernel_ridge_predict",
    "loco_pair_predictions",
    "main",
    "matched_control_indices",
    "metrics_frame",
    "moment_scale",
    "naive_pair_prediction",
    "DEFAULT_ALPHAS",
    "parse_alphas",
    "relative_residual_norm",
    "response_center_vector",
    "run_dosage_interaction",
    "summarize_metric_table",
    "top_residual_programs",
    "vector_r2",
]


@pytest.mark.parametrize("name", FIT_PUBLIC_API)
def test_fit_public_name_importable(name):
    module = importlib.import_module("ping.fit")
    assert hasattr(module, name), f"ping.fit.{name} is no longer importable"
    assert getattr(module, name) is not None


@pytest.mark.parametrize("name", PREDICT_PUBLIC_API)
def test_predict_public_name_importable(name):
    module = importlib.import_module("ping.predict")
    assert hasattr(module, name), f"ping.predict.{name} is no longer importable"
    assert getattr(module, name) is not None


def test_from_import_statements_resolve():
    # Exercises the exact `from ping.X import (...)` form the codebase uses.
    from ping.fit import cell_residual_precision, estimate_precision, gene_program_weights  # noqa: F401
    from ping.predict import (  # noqa: F401
        apply_canonical_observed,
        expected_matched_response,
        fit_entity_kernel_ridge_extrapolation,
        fit_pair_model,
        loco_pair_predictions,
    )
