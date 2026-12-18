"""Known-answer units for helpers in the ping.predict / ping.fit submodules.

These functions (kernels, ridge/GCV, moment scaling, gene-program fitting) are otherwise
only exercised end-to-end by benchmarks; they are tested through the top-level import
surface the benchmarks use.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ping.fit import fit_gene_programs
from ping.predict import (
    descriptor_kernel,
    fit_kernel_ridge_gcv,
    moment_scale,
)


class TestDescriptorKernel:
    def test_cosine_is_identity_for_orthonormal_rows(self):
        x = np.array([[1.0, 0.0], [0.0, 1.0]])
        assert np.allclose(descriptor_kernel(x, x, "cosine"), np.eye(2))

    def test_linear_divides_by_n_features(self):
        x = np.array([[1.0, 0.0], [0.0, 1.0]])
        assert np.allclose(descriptor_kernel(x, x, "linear"), 0.5 * np.eye(2))

    def test_tanimoto_known_values(self):
        x = np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
        k = descriptor_kernel(x, x, "tanimoto")
        assert k[0, 0] == pytest.approx(1.0)
        assert k[1, 1] == pytest.approx(1.0)
        assert k[0, 1] == pytest.approx(0.5)

    def test_unknown_kernel_raises(self):
        with pytest.raises(ValueError):
            descriptor_kernel(np.eye(2), np.eye(2), "not-a-kernel")


class TestFitKernelRidgeGcv:
    def test_reproduces_training_targets_at_small_alpha(self):
        rng = np.random.default_rng(1)
        # 30 features > 25 samples => K is full rank, so small alpha ~ interpolation.
        x = rng.standard_normal((25, 30))
        y = rng.standard_normal((25, 2))
        kernel = x @ x.T
        dual, alphas = fit_kernel_ridge_gcv(kernel, y, np.array([1e-8, 1e-2, 1.0]))
        assert dual.shape == (25, 2)
        assert np.allclose(kernel @ dual, y, atol=1e-3)


class TestMomentScale:
    def test_orthogonal_unit_effects_give_scale_one(self):
        effects = pd.DataFrame(np.eye(3))
        scale, details = moment_scale(effects, np.eye(3))
        assert scale == pytest.approx(1.0)
        assert details["moment_scale"] == pytest.approx(1.0)

    def test_degenerate_effects_raise(self):
        with pytest.raises(ValueError):
            moment_scale(pd.DataFrame(np.zeros((3, 2))), np.eye(2))

    def test_precision_metric_equals_euclidean_scale_of_whitened_effects(self):
        """Norms are Omega-norms: the scale equals the Euclidean scale of the effects whitened by Omega^(1/2)."""
        from ping.predict.pair_model import precision_root

        rng = np.random.default_rng(0)
        effects = rng.normal(size=(6, 4))
        A = rng.normal(size=(4, 4))
        omega = A @ A.T + 4 * np.eye(4)
        root, _ = precision_root(omega)
        scale, _ = moment_scale(pd.DataFrame(effects), omega)
        euclid, _ = moment_scale(pd.DataFrame(effects @ root), np.eye(4))
        assert scale == pytest.approx(euclid, rel=1e-12)


class TestFitGenePrograms:
    def test_disjoint_unit_norm_nonnegative_and_deterministic(self):
        rng = np.random.default_rng(0)
        matrix = rng.normal(size=(60, 20))
        matrix -= matrix.mean(axis=0)
        components, meta = fit_gene_programs(matrix, rank=3, seed=7, restarts=4)
        assert components.shape == (3, 20)
        assert np.all(components >= 0) and np.all(np.isfinite(components))
        assert np.all((components > 0).sum(axis=0) <= 1)  # each gene on at most one program
        assert np.allclose(np.linalg.norm(components, axis=1), 1.0)
        assert 0.0 < meta["explained_energy"] <= 1.0
        assert meta["explained_energy"] == max(meta["explained_energy_by_restart"])
        components2, _ = fit_gene_programs(matrix, rank=3, seed=7, restarts=4)
        assert np.array_equal(components, components2)

    def test_gene_space_fit_is_a_cell_space_fixed_point(self):
        """The fit iterates on Z'Z; its result must satisfy the cell-space definition: the explained energy is
        ||Z H'||^2 / ||Z||^2, and with scores W = Z H' every gene sits on the program it follows best."""
        rng = np.random.default_rng(1)
        scores = rng.normal(size=(200, 4))
        loadings = np.zeros((4, 40))
        loadings[rng.integers(0, 4, size=40), np.arange(40)] = rng.uniform(0.5, 1.5, size=40)
        Z = scores @ loadings + 0.5 * rng.normal(size=(200, 40))
        Z -= Z.mean(axis=0)
        H, meta = fit_gene_programs(Z, rank=4, seed=0, restarts=3)
        W = Z @ H.T
        assert meta["explained_energy"] == pytest.approx(np.sum(W**2) / np.sum(Z**2), rel=1e-12)
        gain = np.maximum(W.T @ Z, 0.0) ** 2 / np.sum(W**2, axis=0)[:, None]
        assigned = H.any(axis=0)
        assert np.array_equal(gain.argmax(axis=0)[assigned], H.argmax(axis=0)[assigned])
        assert np.all(gain[:, ~assigned] == 0)

    def test_rejects_rank_not_below_gene_count(self):
        with pytest.raises(ValueError, match="cannot fit"):
            fit_gene_programs(np.random.default_rng(0).normal(size=(30, 4)), rank=4, seed=0)
