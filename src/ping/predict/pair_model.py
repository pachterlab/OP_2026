"""PING's pair model, shared by drug and genetic perturbations.

For a pair of entities (A, B) -- two drugs or two genes -- with single effects d_A, d_B (control-relative, typically
EB-shrunk), the prediction is

    r_AB = c0 (d_A + d_B) + v_A + v_B

  c0    shared retention factor (prior c0 - 1 ~ N(0, 1)); with the along corrections it sets how much of its own
        effect each entity keeps in combination, c0 + gamma_e, whose mean over entities (``typical_retention``) is the
        identified summary;
  v_e   per-entity correction, the same for every partner of e: v_e = gamma_e d_e + (I - P_e) w_e, with P_e the
        projection onto d_e. gamma_e ~ N(0, lambda_along) is a fractional change of e's own effect in combination
        (saturation or amplification); w_e ~ N(0, lambda_orth sbar^2 I), sbar^2 the mean squared single effect per
        program, turns the pair's direction and is sized against a typical single effect rather than e's own, so an
        entity with little effect alone can still act in combination.

Each training pair's observed response y_i has noise

    eps_i ~ N(0, V_i + sigma2 g_i^rho I),   g_i = ||d_A + d_B||^2 / (2 mean_e ||d_e||^2),

where V_i is known measurement covariance (the pair response's sampling variance plus the two singles' posterior
variances, the singles' term at c0 = 1 so the model stays linear) and sigma2, rho describe the departure the model
does not. lambda_along, lambda_orth, sigma2 (on a log scale) and rho in [0, 1] minimize the exact leave-one-pair-out
squared error of the training pairs in the precision metric, from several starting points; given them, c0 and the
corrections are posterior means. Only the variances' ratios matter much when measurement variance is small, so their
absolute sizes are not identified. Entities without training pairs get v_e = 0.

Optionally the corrections are correlated across entities by an entity kernel K (Cov(gamma_e, gamma_f) =
lambda_along K_ef, Cov(w_e, w_f) = lambda_orth sbar^2 K_ef I; K = I is the model above), so an entity with few or no
training pairs borrows its correction from similar entities. For dosage grids the entities are drugs at given doses
and K is a squared-exponential kernel in log10 dose within each drug (``dose_entity_kernels``); the candidate kernel
with the smallest leave-one-pair-out error is used.

Every norm, projection and error is in the metric of the pooled Gaussian model's precision matrix Omega
(||x||^2 = x Omega x'): the model is fit in whitened coordinates z = x Omega^(1/2) and mapped back exactly.

The fit works in latent coordinates (c0 - 1 and the corrections, each with a standard-normal prior), so its cost
grows with the number of latent columns that pairs share, not with the number of pairs: with a diagonal kernel the
"core" is c0 plus a vertex cover of the pair graph, and every other entity, which then never shares a pair with
another non-core entity, is eliminated block by block (two core entities when every pair shares one of two partners).
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize

RETENTION_PRIOR = 1.0
DOSE_LENGTHS = (2.0, 1.0, 0.5, 0.0)  # log10-dose length scales; 0 = identity
LOG_VARIANCE_BOUNDS = (float(np.log(1e-8)), float(np.log(1e4)))
# Starting points (lambda_along, lambda_orth, rho); sigma2 starts at the departures' unexplained variance.
STARTS = ((0.1, 0.1, 0.5), (1.0, 0.01, 0.0), (0.01, 1.0, 1.0))
TIE_TOLERANCE = 1e-9  # leave-one-pair-out errors within this relative distance of the smallest count as tied
MIN_RELATIVE_SIZE = 1e-6  # floor on g_i, so a pair of two null singles keeps a finite noise variance
HAT_CHUNK = 256  # pairs per batch when forming hat blocks (bounds memory, not results)


@dataclass
class PairModelFit:
    """Fitted pair model. ``corrections[e]`` is v_e in response units; ``predict`` takes (a, b) pairs."""

    single_effects: dict[str, np.ndarray]
    c0: float
    corrections: dict[str, np.ndarray]
    lambda_along: float = field(default=np.nan)
    lambda_orth: float = field(default=np.nan)
    sigma2: float = field(default=np.nan)
    rho: float = field(default=np.nan)
    loo_error: float = field(default=np.nan)
    kernel_index: int = 0
    typical_retention: float = field(default=np.nan)

    def predict(self, pairs: list[tuple[str, str]],
                single_effects: dict[str, np.ndarray] | None = None) -> np.ndarray:
        """Predicted response of each (a, b) pair: c0 (d_a + d_b) + v_a + v_b.

        ``single_effects`` supplies d for entities the model was not fit on (an unseen perturbation enters with its
        predicted single effect and no correction); by default the fit's own single effects are used.
        """
        effects = self.single_effects if single_effects is None else single_effects
        zero = np.zeros_like(next(iter(self.single_effects.values())))
        rows = []
        for a, b in pairs:
            _check_pair(a, b)
            rows.append(self.c0 * (effects[a] + effects[b])
                        + self.corrections.get(a, zero) + self.corrections.get(b, zero))
        return np.vstack(rows)

    def entity_changes(self) -> dict[str, np.ndarray]:
        """Each entity's change in combination, t_e = (c0 - 1) d_e + v_e.

        Every pair's departure from additivity is t_A + t_B, so t_e is what entity e contributes to the departure of
        any pair it is in, whatever the partner. Entities without training pairs have v_e = 0.
        """
        zero = np.zeros_like(next(iter(self.single_effects.values())))
        return {e: (self.c0 - 1.0) * d + self.corrections.get(e, zero) for e, d in self.single_effects.items()}

    def hyperparameters(self) -> dict[str, float]:
        """The estimated hyperparameters and fit diagnostics, for reporting."""
        return {"c0": self.c0, "typical_retention": self.typical_retention,
                "lambda_along": self.lambda_along, "lambda_orth": self.lambda_orth,
                "sigma2": self.sigma2, "rho": self.rho, "loo_error": self.loo_error,
                "kernel_index": self.kernel_index}


def _check_pair(a: str, b: str) -> None:
    if a == b:
        raise ValueError(f"({a}, {a}) is not a pair; predict a single entity from its own effect")


def precision_root(precision: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(Omega^(1/2), Omega^(-1/2)) for a symmetric positive-definite precision matrix (row-vector convention:
    z = x Omega^(1/2) has Euclidean norm equal to x's Omega-norm)."""
    precision = np.asarray(precision, dtype=float)
    values, vectors = np.linalg.eigh(0.5 * (precision + precision.T))
    if values.min() <= 0:
        raise ValueError("precision matrix must be positive definite")
    root = (vectors * np.sqrt(values)) @ vectors.T
    inv_root = (vectors / np.sqrt(values)) @ vectors.T
    return root, inv_root


def dose_entity_kernels(entities: list[str], lengths: tuple[float, ...] = DOSE_LENGTHS) -> list[pd.DataFrame]:
    """Candidate entity kernels for drug-dose entities named ``'<drug>@<dose>'`` (dose as in the grid labels, ``p``
    for the decimal point): K_ef = exp(-(log10 dose_e - log10 dose_f)^2 / (2 l^2)) within a drug, 0 across drugs,
    one kernel per length scale l (l = 0 is the identity). Ordered widest first, so an exact tie in leave-one-pair-out
    error keeps the most borrowing."""
    parsed = [re.fullmatch(r"(.+)@([0-9p.]+)", e) for e in entities]
    if not all(parsed):
        raise ValueError("dose entities must be named '<drug>@<dose>'")
    drug = np.array([m.group(1) for m in parsed])
    logd = np.log10([float(m.group(2).replace("p", ".")) for m in parsed])
    same = np.equal.outer(drug, drug)
    out = []
    for ell in lengths:
        K = np.eye(len(entities)) if ell == 0 else same * np.exp(-np.subtract.outer(logd, logd) ** 2 / (2 * ell ** 2))
        out.append(pd.DataFrame(K, index=entities, columns=entities))
    return out


def _add_at(target: np.ndarray, index: tuple, values) -> None:
    """``np.add.at(target, index, values)`` (repeated indices accumulate) through one bincount, which is much faster
    for the many-element scatters of the latent solve. ``target`` must be C-contiguous."""
    flat = np.ravel_multi_index(np.broadcast_arrays(*index), target.shape)
    values = np.broadcast_to(values, flat.shape)
    target.reshape(-1)[:] += np.bincount(flat.ravel(), weights=values.ravel(), minlength=target.size)


def _vertex_cover(pairs: list[tuple[str, str]]) -> set[str]:
    """A small set of entities touching every pair (greedy: repeatedly take the entity in the most uncovered
    pairs, ties by name). Any cover gives the same fit; a smaller one makes it faster."""
    uncovered = [set(pr) for pr in pairs]
    cover: set[str] = set()
    while uncovered:
        counts: dict[str, int] = {}
        for pr in uncovered:
            for e in pr:
                counts[e] = counts.get(e, 0) + 1
        best = min(counts, key=lambda e: (-counts[e], e))
        cover.add(best)
        uncovered = [pr for pr in uncovered if best not in pr]
    return cover


class _Problem:
    """A training set in whitened coordinates: everything that does not depend on the hyperparameters."""

    def __init__(self, single_effects, single_variance, train_pairs, pair_variance, root, K):
        ents = sorted(single_effects)
        p = root.shape[0]
        for a, b, _ in train_pairs:
            _check_pair(a, b)
            for e in (a, b):
                if e not in single_variance:
                    raise ValueError(f"no single-effect variance for {e!r}")
        if len(pair_variance) != len(train_pairs):
            raise ValueError("pair_variance must have one entry per training pair")
        self.ents, self.p, self.K = ents, p, K
        self.pos = {e: i for i, e in enumerate(ents)}
        D = np.vstack([np.asarray(single_effects[e], dtype=float) @ root for e in ents])
        self.D = D
        U = D / np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-12)
        self.Q = np.eye(p)[None] - U[:, :, None] * U[:, None, :]
        self.sbar2 = float((D ** 2).sum(1).mean() / p) or 1.0
        self.pairs = [(a, b) for a, b, _ in train_pairs]
        self.n = len(self.pairs)
        S = np.vstack([D[self.pos[a]] + D[self.pos[b]] for a, b in self.pairs])
        self.S = S
        ref = 2.0 * float((D ** 2).sum(1).mean()) or 1.0
        self.size = np.maximum((S ** 2).sum(1) / ref, MIN_RELATIVE_SIZE)
        self.T = np.vstack([np.asarray(r, dtype=float) @ root for _, _, r in train_pairs]) - S

        def whitened_cov(v):
            v = np.asarray(v, dtype=float)
            if v.shape != (p,) or not np.all(np.isfinite(v)) or np.any(v < 0):
                raise ValueError("variances must be finite, non-negative and one per program")
            return root @ np.diag(v) @ root

        single_cov = {e: whitened_cov(single_variance[e]) for e in {x for pr in self.pairs for x in pr}}
        self.V = np.stack([whitened_cov(pair_variance[i]) + single_cov[a] + single_cov[b]
                           for i, (a, b) in enumerate(self.pairs)]) if self.n else np.zeros((0, p, p))
        self.has_pair = np.zeros(len(ents), dtype=bool)
        for a, b in self.pairs:
            self.has_pair[self.pos[a]] = self.has_pair[self.pos[b]] = True
        self.diagonal = K is None or np.count_nonzero(K - np.diag(np.diag(K))) == 0
        if self.diagonal:
            self.kdiag = np.ones(len(ents)) if K is None else np.clip(np.diag(K), 0.0, None)
            self.core = sorted(_vertex_cover(self.pairs))
            # Index arrays for the vectorized leave-one-out: entity of each pair end, core offsets, non-core entities.
            q = 1 + p
            self.a_idx = np.array([self.pos[a] for a, _ in self.pairs], dtype=int)
            self.b_idx = np.array([self.pos[b] for _, b in self.pairs], dtype=int)
            # Entity-by-pair incidence of each pair's first and second member, for summing per-pair terms by entity.
            from scipy.sparse import csr_matrix

            ones, cols = np.ones(self.n), np.arange(self.n)
            self.inc_a = csr_matrix((ones, (self.a_idx, cols)), shape=(len(ents), self.n))
            self.inc_b = csr_matrix((ones, (self.b_idx, cols)), shape=(len(ents), self.n))
            core_pos = {self.pos[e]: 1 + j * q for j, e in enumerate(self.core)}
            self.core_idx = np.array([self.pos[e] for e in self.core], dtype=int)
            self.side_idx = np.array(sorted({self.pos[x] for pr in self.pairs for x in pr} - set(core_pos)), dtype=int)
            side_slot = {e: k for k, e in enumerate(self.side_idx)}
            a_core = np.array([i in core_pos for i in self.a_idx])
            b_core = np.array([i in core_pos for i in self.b_idx])
            both = a_core & b_core
            self.both_pairs = np.flatnonzero(both)
            self.both_off = (np.array([core_pos[i] for i in self.a_idx[both]], dtype=int),
                             np.array([core_pos[i] for i in self.b_idx[both]], dtype=int))
            # Pairs with one non-core end: (pair, slot of the non-core entity, offset of its core partner, whether
            # the non-core entity is the pair's first member).
            side_pairs = np.flatnonzero(~both)
            side_is_a = ~a_core[side_pairs]
            self.side_pairs = side_pairs
            self.side_is_a = side_is_a
            self.side_slot = np.array([side_slot[self.a_idx[i] if s else self.b_idx[i]]
                                       for i, s in zip(side_pairs, side_is_a)], dtype=int)
            self.side_partner_off = np.array([core_pos[self.b_idx[i] if s else self.a_idx[i]]
                                              for i, s in zip(side_pairs, side_is_a)], dtype=int)
            self.core_off = np.array([core_pos[i] for i in self.core_idx], dtype=int)
            self.core_mask = np.zeros(len(ents), dtype=bool)
            self.core_mask[self.core_idx] = True
            self.core_offset_of = np.full(len(ents), -1, dtype=int)
            self.core_offset_of[self.core_idx] = self.core_off
            # Supports: a non-core entity couples only to c0 and its core partners' blocks, and so does every pair it
            # is in; a pair of two core entities touches c0 and their two blocks. Each support is a list of core
            # latent indices padded with the index ``core_size`` (a zero row and column appended to the core).
            self.core_size = 1 + len(self.core) * q
            ar = np.arange(q)
            partners = [sorted({int(o) for o, k in zip(self.side_partner_off, self.side_slot) if k == s})
                        for s in range(len(self.side_idx))]
            side_support = [np.concatenate([[0]] + [o + ar for o in offs]) for offs in partners]
            self.side_partner_pos = np.array([1 + q * partners[k].index(int(o))
                                              for o, k in zip(self.side_partner_off, self.side_slot)], dtype=int)
            pair_support = [None] * self.n
            for i, k in zip(side_pairs, self.side_slot):
                pair_support[i] = side_support[k]
            for i, oa, ob in zip(self.both_pairs, *self.both_off):
                pair_support[i] = np.concatenate([[0], oa + ar, ob + ar])

            def padded(rows):
                width = max((len(r) for r in rows), default=1)
                out = np.full((len(rows), width), self.core_size, dtype=int)
                for j, r in enumerate(rows):
                    out[j, :len(r)] = r
                return out

            self.side_support = padded(side_support)
            self.side_inc = csr_matrix((np.ones(len(side_pairs)), (self.side_slot, np.arange(len(side_pairs)))),
                                       shape=(len(self.side_idx), len(side_pairs)))
            self.pair_support = padded(pair_support) if self.n else np.zeros((0, 1), dtype=int)
            # Each pair's own core latents before elimination (c0 and its core members' blocks), for the gradient.
            raw = np.full((self.n, 1 + 2 * q), self.core_size, dtype=int)
            raw[:, 0] = 0
            for i, oa, ob in zip(self.both_pairs, *self.both_off):
                raw[i, 1:] = np.concatenate([oa + ar, ob + ar])
            for i, o in zip(side_pairs, self.side_partner_off):
                raw[i, 1:1 + q] = o + ar
            self.raw_support = raw
        else:
            values, vectors = np.linalg.eigh(0.5 * (K + K.T))
            self.Kroot = (vectors * np.sqrt(np.clip(values, 0.0, None))) @ vectors.T
            # Unscaled loadings of every pair on the along (E) and orthogonal (E p) latents; the hyperparameters
            # only scale them.
            R = self.Kroot
            self.along_load = np.stack([np.outer(D[self.pos[a]], R[self.pos[a]]) + np.outer(D[self.pos[b]], R[self.pos[b]])
                                        for a, b in self.pairs]) if self.n else np.zeros((0, p, len(ents)))
            self.orth_load = np.stack([np.kron(R[self.pos[a]][None, :], self.Q[self.pos[a]])
                                       + np.kron(R[self.pos[b]][None, :], self.Q[self.pos[b]])
                                       for a, b in self.pairs]) if self.n else np.zeros((0, p, len(ents) * p))

    def unexplained_variance(self) -> float:
        """Mean per-program variance of the departures beyond their measurement variance (a starting value)."""
        total = float((self.T ** 2).mean())
        measured = float(np.mean(np.trace(self.V, axis1=1, axis2=2)) / self.p)
        return max(total - measured, 1e-3 * total, 1e-8)

    # --- latent loadings -----------------------------------------------------------------------------------------

    def _block(self, e, la, lo):
        """Entity e's latent block (diagonal kernel): [along column, p orthogonal columns]."""
        i = self.pos[e]
        k = self.kdiag[i]
        return np.hstack([np.sqrt(la * k) * self.D[i][:, None], np.sqrt(lo * self.sbar2 * k) * self.Q[i]])

    def loadings(self, la, lo):
        """(core size, per-pair (core column indices, p x len loading), per-pair (non-core entity or None, block),
        block size)."""
        p = self.p
        pair_core, pair_side = [], []
        if self.diagonal:
            q = 1 + p
            offset = {e: 1 + j * q for j, e in enumerate(self.core)}
            for i, (a, b) in enumerate(self.pairs):
                idx, load, side = [np.array([0])], [np.sqrt(RETENTION_PRIOR) * self.S[i][:, None]], None
                for e in (a, b):
                    if e in offset:
                        idx.append(offset[e] + np.arange(q))
                        load.append(self._block(e, la, lo))
                    else:
                        side = (e, self._block(e, la, lo))
                pair_core.append((np.concatenate(idx), np.hstack(load)))
                pair_side.append(side)
            return 1 + len(self.core) * q, pair_core, pair_side, q
        E = len(self.ents)
        size = 1 + E + E * p
        every = np.arange(size)
        R = self.Kroot
        for i, (a, b) in enumerate(self.pairs):
            ia, ib = self.pos[a], self.pos[b]
            along = np.sqrt(la) * (np.outer(self.D[ia], R[ia]) + np.outer(self.D[ib], R[ib]))
            orth = np.sqrt(lo * self.sbar2) * (np.kron(R[ia][None, :], self.Q[ia]) + np.kron(R[ib][None, :], self.Q[ib]))
            pair_core.append((every, np.hstack([np.sqrt(RETENTION_PRIOR) * self.S[i][:, None], along, orth])))
            pair_side.append(None)
        return size, pair_core, pair_side, 0

    # --- the Gaussian computation ----------------------------------------------------------------------------------

    def posterior(self, la, lo, sigma2, rho, need_loo=False):
        """The latent posterior mean and (optionally) leave-one-pair-out errors, by Woodbury in latent coordinates
        with each pair's noise whitened by its Cholesky factor and the non-core entities eliminated block by block
        (a per-pair loop; ``loo_errors`` is the vectorized form used in the hyperparameter search)."""
        n, p = self.n, self.p
        size, pair_core, pair_side, q = self.loadings(la, lo)
        N = self.V + (sigma2 * self.size ** rho)[:, None, None] * np.eye(p)[None]
        L = np.linalg.cholesky(N)
        Linv = np.linalg.inv(L)
        yh = (Linv @ self.T[:, :, None])[:, :, 0]
        Mc = np.eye(size)
        gc = np.zeros(size)
        side_M, side_cross, side_g = {}, {}, {}
        hat_core, hat_side = [], []
        for i in range(n):
            idx, Bc = pair_core[i]
            Bh = Linv[i] @ Bc
            hat_core.append(Bh)
            Mc[np.ix_(idx, idx)] += Bh.T @ Bh
            gc[idx] += Bh.T @ yh[i]
            if pair_side[i] is None:
                hat_side.append(None)
                continue
            e, W = pair_side[i]
            Wh = Linv[i] @ W
            hat_side.append(Wh)
            side_M[e] = side_M.get(e, np.eye(q)) + Wh.T @ Wh
            side_g[e] = side_g.get(e, np.zeros(q)) + Wh.T @ yh[i]
            cross = side_cross.setdefault(e, {})
            for j, col in enumerate(idx):
                cross[col] = cross.get(col, np.zeros(q)) + Wh.T @ Bh[:, j]
        side = {}
        for e, Mee in side_M.items():
            cols = np.array(sorted(side_cross[e]))
            MeC = np.column_stack([side_cross[e][c] for c in cols])
            Mee_inv = np.linalg.inv(Mee)
            A = Mee_inv @ MeC
            Mc[np.ix_(cols, cols)] -= MeC.T @ A
            gc[cols] -= A.T @ side_g[e]
            side[e] = (cols, A, Mee_inv)
        Mc = 0.5 * (Mc + Mc.T)
        Sc = np.linalg.inv(Mc)
        Sc = 0.5 * (Sc + Sc.T)
        zc = Sc @ gc
        z_side = {e: Mee_inv @ side_g[e] - A @ zc[cols] for e, (cols, A, Mee_inv) in side.items()}
        loo = None
        if need_loo:
            loo = np.zeros((n, p))
            eye = np.eye(p)
            for i in range(n):
                idx, _ = pair_core[i]
                Bh = hat_core[i]
                fitted = Bh @ zc[idx]
                H = Bh @ Sc[np.ix_(idx, idx)] @ Bh.T
                if hat_side[i] is not None:
                    e = pair_side[i][0]
                    cols, A, Mee_inv = side[e]
                    Wh = hat_side[i]
                    fitted = fitted + Wh @ z_side[e]
                    SeC = -A @ Sc[np.ix_(cols, idx)]
                    See = Mee_inv + A @ Sc[np.ix_(cols, cols)] @ A.T
                    cross = Wh @ SeC @ Bh.T
                    H = H + cross + cross.T + Wh @ See @ Wh.T
                loo[i] = L[i] @ np.linalg.solve(eye - H, yh[i] - fitted)
        return (zc, z_side, size, q), loo

    def _whiten(self, sigma2, rho):
        """Each pair's noise covariance N_i = V_i + sigma2 g_i^rho I, its Cholesky factor and inverse, and the
        whitened departures."""
        N = self.V + (sigma2 * self.size ** rho)[:, None, None] * np.eye(self.p)[None]
        L = np.linalg.cholesky(N)
        Linv = np.linalg.inv(L)
        return L, Linv, (Linv @ self.T[:, :, None])[:, :, 0]

    def _by_entity(self, per_a, per_b):
        """Sum per-pair terms of each pair's first and second member by entity."""
        n, shape = self.n, per_a.shape[1:]
        return (self.inc_a @ per_a.reshape(n, -1) + self.inc_b @ per_b.reshape(n, -1)).reshape(len(self.ents), *shape)

    def _per_side(self, per_pair):
        """Sum per-side-pair terms (side pairs x ...) by the pair's non-core entity (sides x ...)."""
        return (self.side_inc @ per_pair.reshape(len(per_pair), -1)).reshape(len(self.side_idx), *per_pair.shape[1:])

    def _diagonal_system(self, la, lo, Linv):
        """The diagonal-kernel latent system for given loadings and noise, data aside: the whitened loadings, the
        inverse of the core block after eliminating the non-core entities, each pair's core loadings on its support
        and its hat block H_i."""
        n, p = self.n, self.p
        q = 1 + p
        ar = np.arange(q)
        hS = np.sqrt(RETENTION_PRIOR) * (Linv @ self.S[:, :, None])[:, :, 0]
        k = self.kdiag
        W = np.concatenate([(np.sqrt(la * k)[:, None] * self.D)[:, :, None],
                            np.sqrt(lo * self.sbar2 * k)[:, None, None] * self.Q], axis=2)
        hWa = Linv @ W[self.a_idx]
        hWb = Linv @ W[self.b_idx]
        Mee = self._by_entity(hWa.transpose(0, 2, 1) @ hWa, hWb.transpose(0, 2, 1) @ hWb) + np.eye(q)[None]
        Mce = self._by_entity((hS[:, None, :] @ hWa)[:, 0], (hS[:, None, :] @ hWb)[:, 0])
        X = hWa.transpose(0, 2, 1) @ hWb  # M block (a, b) of each pair
        size = self.core_size
        # The core system, with one zero row and column appended as the target of padded support indices.
        Mc = np.eye(size + 1)
        Mc[size, size] = 0.0
        Mc[0, 0] += float((hS ** 2).sum())
        for e, off in zip(self.core_idx, self.core_off):
            Mc[0, off:off + q] = Mce[e]
            Mc[off:off + q, 0] = Mce[e]
            Mc[off:off + q, off:off + q] = Mee[e]
        if len(self.both_pairs):
            oa, ob = self.both_off
            rows = oa[:, None, None] + ar[None, :, None]
            cols = ob[:, None, None] + ar[None, None, :]
            _add_at(Mc, (rows, cols), X[self.both_pairs])
            _add_at(Mc, (cols, rows), X[self.both_pairs])
        # Every pair's whitened loading on the core latents, on its support: the c0 column plus its core members'
        # blocks (a pair of two core entities: their blocks at positions 1 and 1 + q).
        J = self.pair_support
        UJ = np.zeros((n, p, J.shape[1]))
        UJ[:, :, 0] = hS
        both = self.both_pairs
        if len(both):
            UJ[both, :, 1:1 + q] = hWa[both]
            UJ[both, :, 1 + q:1 + 2 * q] = hWb[both]
        H = np.zeros((n, p, p))
        out = {"hS": hS, "hWa": hWa, "hWb": hWb, "UJ": UJ}
        if len(self.side_idx):
            # Eliminate each non-core entity: its coupling MeC to the core lives on its support (c0 and its
            # partners' blocks), so its Schur update and its pairs' loadings are formed there.
            JS = self.side_support
            sp, slot, pos = self.side_pairs, self.side_slot, self.side_partner_pos
            MeC = np.zeros((len(self.side_idx), q, JS.shape[1]))
            MeC[:, :, 0] = Mce[self.side_idx]
            Xs = X[sp]
            Xs = np.where(self.side_is_a[:, None, None], Xs, np.transpose(Xs, (0, 2, 1)))
            _add_at(MeC, (slot[:, None, None], ar[None, :, None], pos[:, None, None] + ar[None, None, :]), Xs)
            Mp_inv = np.linalg.inv(Mee[self.side_idx])
            A = Mp_inv @ MeC
            _add_at(Mc, (JS[:, :, None], JS[:, None, :]), -(MeC.transpose(0, 2, 1) @ A))
            Wsp = np.where(self.side_is_a[:, None, None], hWa[sp], hWb[sp])  # the non-core member's block
            Wcp = np.where(self.side_is_a[:, None, None], hWb[sp], hWa[sp])  # the core member's block
            UJ[sp[:, None, None], np.arange(p)[None, :, None], pos[:, None, None] + ar[None, None, :]] += Wcp
            UJ[sp, :, :JS.shape[1]] -= Wsp @ A[slot]
            H[sp] = Wsp @ Mp_inv[slot] @ Wsp.transpose(0, 2, 1)
            out.update(A=A, Mp_inv=Mp_inv, Wsp=Wsp, Wcp=Wcp)
        core = Mc[:size, :size]
        factor = cho_factor(0.5 * (core + core.T), lower=True)
        Sc = np.zeros((size + 1, size + 1))
        Sc[:size, :size] = cho_solve(factor, np.eye(size))
        if 2 * J.shape[1] < size:
            for c in range(0, n, HAT_CHUNK):  # each pair's hat block from the core inverse on its support
                Jc, Uc = J[c:c + HAT_CHUNK], UJ[c:c + HAT_CHUNK]
                H[c:c + HAT_CHUNK] += Uc @ Sc[Jc[:, :, None], Jc[:, None, :]] @ Uc.transpose(0, 2, 1)
        else:  # supports nearly as wide as the core: one product with the whole inverse is cheaper
            U = np.zeros((n, p, size + 1))
            U[np.arange(n)[:, None, None], np.arange(p)[None, :, None], J[:, None, :]] = UJ
            P = (U.reshape(n * p, size + 1) @ Sc).reshape(n, p, size + 1)
            H += P @ U.transpose(0, 2, 1)
        out.update(Sc=Sc, H=H)
        return out

    def _diagonal_solve(self, system, x):
        """Latent posterior mean and fitted values for whitened data x (n x p) in a diagonal-kernel system:
        (core latents, padded; non-core entities' latents, m x q; fitted values n x p)."""
        p = self.p
        q = 1 + p
        hS, hWa, hWb = system["hS"], system["hWa"], system["hWb"]
        g = np.zeros(self.core_size + 1)
        g[0] = float((hS * x).sum())
        ge = self._by_entity((x[:, None, :] @ hWa)[:, 0], (x[:, None, :] @ hWb)[:, 0])
        g[self.core_off[:, None] + np.arange(q)[None, :]] = ge[self.core_idx]
        zS = np.zeros((len(self.side_idx), q))
        if len(self.side_idx):
            A, Mp_inv, JS = system["A"], system["Mp_inv"], self.side_support
            gp = ge[self.side_idx]
            _add_at(g, (JS,), -(A.transpose(0, 2, 1) @ gp[:, :, None])[:, :, 0])
        zC = system["Sc"] @ g
        fit = (system["UJ"] @ zC[self.pair_support][:, :, None])[:, :, 0]
        if len(self.side_idx):
            own = (Mp_inv @ gp[:, :, None])[:, :, 0]
            zS = own - (A @ zC[JS][:, :, None])[:, :, 0]
            fit[self.side_pairs] += (system["Wsp"] @ own[self.side_slot][:, :, None])[:, :, 0]
        return zC, zS, fit

    def _dense_system(self, la, lo, Linv, yh):
        """The dense (correlated-kernel) latent system: every pair loads on every latent."""
        n, p = self.n, self.p
        B = np.concatenate([np.sqrt(RETENTION_PRIOR) * self.S[:, :, None], np.sqrt(la) * self.along_load,
                            np.sqrt(lo * self.sbar2) * self.orth_load], axis=2)
        Bh = Linv @ B
        flat = Bh.reshape(n * p, -1)
        M = np.eye(flat.shape[1]) + flat.T @ flat
        Lm = np.linalg.cholesky(M)
        Mi = cho_solve((Lm, True), np.eye(M.shape[0]))
        z = Mi @ (flat.T @ yh.reshape(-1))
        G = solve_triangular(Lm, flat.T, lower=True).T.reshape(n, p, -1)
        H = G @ G.transpose(0, 2, 1)
        fit = (Bh @ z[None, :, None])[:, :, 0]
        return Bh, Mi, z, H, fit

    def loo_errors(self, la, lo, sigma2, rho):
        """Exact leave-one-pair-out errors (n x p, whitened coordinates), vectorized over pairs; equal to
        ``posterior(..., need_loo=True)[1]``. Pair i's error is e_i = L_i (I - H_i)^(-1) (yh_i - fit_i), with L_i its
        noise Cholesky factor, yh_i its whitened departure and H_i = B_i M^(-1) B_i' its hat block. With a diagonal
        kernel, H_i = U_i Sc U_i' + W_i Mp^(-1) W_i', where Sc is the inverse of the core block after eliminating the
        non-core entities, W_i the pair's non-core block and U_i its core loadings minus W_i's coupling to the core."""
        L, Linv, yh = self._whiten(sigma2, rho)
        if self.diagonal:
            system = self._diagonal_system(la, lo, Linv)
            H, fit = system["H"], self._diagonal_solve(system, yh)[2]
        else:
            _, _, _, H, fit = self._dense_system(la, lo, Linv, yh)
        return (L @ np.linalg.solve(np.eye(self.p)[None] - H, (yh - fit)[:, :, None]))[:, :, 0]

    def loo_objective(self, la, lo, sigma2, rho):
        """The summed squared leave-one-pair-out error F and its exact gradient in (log lambda_along,
        log lambda_orth, log sigma2, rho).

        With C the covariance of all training departures, G = C^(-1), alpha = G y and u_i = G_ii^(-1) e_i,
        dF = tr(dC Gamma), Gamma = -2 alpha (G u)' + 2 G W G, W = blockdiag(e_i u_i'). In whitened coordinates this
        needs the posterior means z (data) and z^u (data u~ = L^(-1) u), the hat blocks, and selected blocks of
        X = sum_j (M^(-1) beta_j)(M^(-1) gamma_j)', beta_j = B_j' e~_j, gamma_j = B_j' u~_j: dF/dlog lambda_k =
        -2 z_k.z^u_k + 2 tr_k X over that hyperparameter's latents, and dF/dlog sigma2 (or drho) = sum_i s_i tau_i
        (times log g_i), s_i = sigma2 g_i^rho, tau_i = tr(L_i^(-1) L_i^(-T) Gamma~_ii)."""
        n, p = self.n, self.p
        L, Linv, yh = self._whiten(sigma2, rho)
        Pw = Linv @ Linv.transpose(0, 2, 1)  # L_i^(-1) L_i^(-T): the sigma2 direction s_i I in whitened coordinates
        eye = np.eye(p)[None]
        if self.diagonal:
            system = self._diagonal_system(la, lo, Linv)
            zC, zS, fit = self._diagonal_solve(system, yh)
            H = system["H"]
        else:
            Bh, Mi, z, H, fit = self._dense_system(la, lo, Linv, yh)
        r = yh - fit
        IH = eye - H
        et = np.linalg.solve(IH, r[:, :, None])[:, :, 0]               # e~_i = L_i^(-1) e_i
        e = (L @ et[:, :, None])[:, :, 0]
        F = float((e ** 2).sum())
        ut = np.linalg.solve(IH, (L.transpose(0, 2, 1) @ e[:, :, None]))[:, :, 0]  # u~_i = L_i^(-1) u_i

        def quad(x, y):  # x_i' L_i^(-1) L_i^(-T) y_i per pair
            return (x[:, :, None] * (Pw @ y[:, :, None])).sum(axis=(1, 2))

        if self.diagonal:
            zuC, zuS, fitu = self._diagonal_solve(system, ut)
            q = 1 + p
            ar = np.arange(q)
            size = self.core_size
            along_c, orth_c = self.core_off, (self.core_off[:, None] + 1 + np.arange(p)).ravel()
            zz = zC * zuC
            zz_along = zz[along_c].sum() + (zS[:, 0] * zuS[:, 0]).sum()
            zz_orth = zz[orth_c].sum() + (zS[:, 1:] * zuS[:, 1:]).sum()
            hS, hWa, hWb, Sc = system["hS"], system["hWa"], system["hWb"], system["Sc"]

            def core_rhs(v):
                """Core right-hand sides of M^(-1) applied to each pair's latent vector B_j' v_j, after
                elimination (size + 1 x n), and the non-core member's part of B_j' v_j (side pairs x q)."""
                Rhs = np.zeros((size + 1, n))
                Rhs[0] = (hS * v).sum(1)
                for idx_arr, hW in ((self.a_idx, hWa), (self.b_idx, hWb)):
                    rows = np.flatnonzero(self.core_mask[idx_arr])
                    offs = self.core_offset_of[idx_arr[rows]]
                    Rhs[offs[:, None] + ar[None, :], rows[:, None]] += (v[rows][:, None, :] @ hW[rows])[:, 0]
                if not len(self.side_idx):
                    return Rhs, None
                sp, slot = self.side_pairs, self.side_slot
                side_v = (v[sp][:, None, :] @ system["Wsp"])[:, 0]
                _add_at(Rhs, (self.side_support[slot], sp[:, None]),
                          -(system["A"][slot].transpose(0, 2, 1) @ side_v[:, :, None])[:, :, 0])
                return Rhs, side_v

            RB, sb = core_rhs(et)
            RG, sg = core_rhs(ut)
            CB, CG = Sc @ RB, Sc @ RG
            Xcc = CB @ CG.T
            dX = np.diag(Xcc)
            tr_along, tr_orth = dX[along_c].sum(), dX[orth_c].sum()
            # Per pair: tr(Pw_i B_i X B_i') over its own latents (c0, core members, non-core member).
            R = self.raw_support
            Vr = np.zeros((n, p, R.shape[1]))
            Vr[:, :, 0] = hS
            both = self.both_pairs
            if len(both):
                Vr[both, :, 1:1 + q] = hWa[both]
                Vr[both, :, 1 + q:] = hWb[both]
            if len(self.side_idx):
                Vr[self.side_pairs, :, 1:1 + q] = system["Wcp"]
            NV = Pw @ Vr
            tr_pair = (NV * (Vr @ Xcc[R[:, :, None], R[:, None, :]])).sum(axis=(1, 2))
            if len(self.side_idx):
                A, Mp_inv, JS, Wsp = system["A"], system["Mp_inv"], self.side_support, system["Wsp"]
                sp, slot = self.side_pairs, self.side_slot
                t = (Mp_inv[slot] @ sb[:, :, None])[:, :, 0]       # M^(-1) beta_j on its own non-core block
                w = (Mp_inv[slot] @ sg[:, :, None])[:, :, 0]
                a_ = (A[slot] @ CB[JS[slot], sp[:, None]][:, :, None])[:, :, 0]
                b_ = (A[slot] @ CG[JS[slot], sp[:, None]][:, :, None])[:, :, 0]
                XS = Xcc[JS[:, :, None], JS[:, None, :]]          # m x ms x ms
                AXA = A @ XS @ A.transpose(0, 2, 1)                 # m x q x q
                Xss = AXA + self._per_side(t[:, :, None] * w[:, None, :] - t[:, :, None] * b_[:, None, :]
                                           - a_[:, :, None] * w[:, None, :])
                dS = np.diagonal(Xss, axis1=1, axis2=2)
                tr_along += dS[:, 0].sum()
                tr_orth += dS[:, 1:].sum()
                # Core-to-side blocks of X at each side pair's own core latents.
                Ys = self._per_side(CB[:, sp].T[:, :, None] * w[:, None, :])
                Zs = self._per_side(t[:, :, None] * CG[:, sp].T[:, None, :])
                Rs = R[sp]
                XRJ = Xcc[Rs[:, :, None], JS[slot][:, None, :]]      # n_sp x (1+2q) x ms
                XJR = Xcc[JS[slot][:, :, None], Rs[:, None, :]]
                Xcs = Ys[slot[:, None], Rs] - XRJ @ A[slot].transpose(0, 2, 1)
                Xsc = Zs[slot[:, None, None], np.arange(q)[None, :, None], Rs[:, None, :]] - A[slot] @ XJR
                NW = Pw[sp] @ Wsp
                tr_pair[sp] += ((NV[sp] * (Wsp @ Xsc)).sum(axis=(1, 2))
                                + (NW * (Vr[sp] @ Xcs)).sum(axis=(1, 2))
                                + (NW * (Wsp @ Xss[slot])).sum(axis=(1, 2)))
        else:
            fitu = (Bh @ (Mi @ np.einsum("npl,np->l", Bh, ut))[None, :, None])[:, :, 0]
            zu = Mi @ np.einsum("npl,np->l", Bh, ut)
            E = len(self.ents)
            along, orth = np.arange(1, 1 + E), np.arange(1 + E, z.shape[0])
            zz = z * zu
            zz_along, zz_orth = zz[along].sum(), zz[orth].sum()
            CB = Mi @ np.einsum("npl,np->ln", Bh, et)
            CG = Mi @ np.einsum("npl,np->ln", Bh, ut)
            dX = (CB * CG).sum(axis=1)
            tr_along, tr_orth = dX[along].sum(), dX[orth].sum()
            PB, PG = Bh @ CB, Bh @ CG                                   # n x p x n
            tr_pair = np.einsum("npj,npq,nqj->n", PB, Pw, PG)
        own_hat = quad(et, ut) - quad(et, (H @ ut[:, :, None])[:, :, 0]) - quad((H @ et[:, :, None])[:, :, 0], ut)
        tau = -2.0 * quad(ut - fitu, r) + 2.0 * (own_hat + tr_pair)
        s = sigma2 * self.size ** rho
        grad = np.array([-2.0 * zz_along + 2.0 * tr_along, -2.0 * zz_orth + 2.0 * tr_orth,
                         float((s * tau).sum()), float((s * np.log(self.size) * tau).sum())])
        return F, grad

    def parameters(self, latent, la, lo):
        """(c0, whitened corrections) from the latent posterior mean."""
        zc, z_side, size, q = latent
        c0 = 1.0 + np.sqrt(RETENTION_PRIOR) * float(zc[0])
        v = {}
        if self.diagonal:
            blocks = {e: zc[1 + j * q: 1 + (j + 1) * q] for j, e in enumerate(self.core)}
            blocks.update(z_side)
            for e, z in blocks.items():
                v[e] = self._block(e, la, lo) @ z
            return c0, v
        E, p = len(self.ents), self.p
        gamma = np.sqrt(la) * self.Kroot @ zc[1:1 + E]
        w = (np.sqrt(lo * self.sbar2) * (self.Kroot @ zc[1 + E:].reshape(E, p)))
        reached = (np.abs(self.K) @ self.has_pair) > 0
        for i, e in enumerate(self.ents):
            if reached[i]:
                v[e] = gamma[i] * self.D[i] + self.Q[i] @ w[i]
        return c0, v


# --- parallel execution -----------------------------------------------------------------------------------------
# The leave-one-combination-out folds, and within one fit its (kernel, starting point) optimizations, are
# independent; they run in a pool of single-threaded worker processes, as many as the BLAS thread budget the caller
# runs under (OMP_NUM_THREADS, else the CPU count), so a step keeps its core budget. Results are identical to a serial
# run: every task is computed the same way and ties are resolved in task order. Workers run their own fits serially.

_IN_WORKER = False
_LIMITS = None
_POOL: dict = {}


def _workers() -> int:
    if _IN_WORKER:
        return 1
    value = os.environ.get("OMP_NUM_THREADS", "")
    return max(1, int(value)) if value.isdigit() else max(1, os.cpu_count() or 1)


def _init_worker() -> None:
    global _IN_WORKER, _LIMITS
    _IN_WORKER = True
    from threadpoolctl import threadpool_limits

    _LIMITS = threadpool_limits(1)  # kept referenced so the limit holds for the worker's lifetime


def _map(function, tasks: list) -> list:
    """``[function(*t) for t in tasks]``, in a persistent worker pool when there are several tasks and workers."""
    workers = min(_workers(), len(tasks))
    if workers <= 1:
        return [function(*t) for t in tasks]
    pool = _POOL.get(workers)
    if pool is None:
        import atexit
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                   initializer=_init_worker)
        atexit.register(pool.shutdown)
        _POOL[workers] = pool
    # Workers start lazily, while tasks are submitted. A spawned process re-imports the caller's main script unless
    # __main__ names none; the tasks only need this module, so hide it then (a benchmark script importing scanpy and
    # GEARS would otherwise cost each worker ~15 s).
    main = sys.modules.get("__main__")
    saved = {k: main.__dict__.pop(k) for k in ("__file__", "__spec__") if main is not None and k in main.__dict__}
    if main is not None and "__spec__" in saved:
        main.__spec__ = None
    try:
        futures = [pool.submit(function, *t) for t in tasks]
    finally:
        if main is not None:
            main.__dict__.update(saved)
    return [f.result() for f in futures]


# --- hyperparameter search --------------------------------------------------------------------------------------

def _starts(problem: _Problem, corrections: bool) -> list[np.ndarray]:
    """Starting points of the search: log variances (and rho) from STARTS, sigma2 at the unexplained variance."""
    s0 = np.log(problem.unexplained_variance())
    if corrections:
        return [np.array([np.log(la0), np.log(lo0), s0, rho0]) for la0, lo0, rho0 in STARTS]
    return [np.array([s0, rho0]) for rho0 in sorted({s[2] for s in STARTS})]


def _unpack(theta, corrections: bool) -> tuple[float, float, float, float]:
    if corrections:
        return float(np.exp(theta[0])), float(np.exp(theta[1])), float(np.exp(theta[2])), float(theta[3])
    return 0.0, 0.0, float(np.exp(theta[0])), float(theta[1])


def _minimize_from(problem: _Problem, corrections: bool, start: np.ndarray) -> tuple[float, np.ndarray]:
    """One L-BFGS-B search of the exact leave-one-pair-out squared error (with its exact gradient) over the
    logarithms of the variances and rho, within numerical bounds. Returns (summed squared error, theta)."""
    lo_b, hi_b = LOG_VARIANCE_BOUNDS
    bounds = [(lo_b, hi_b)] * 3 + [(0.0, 1.0)] if corrections else [(lo_b, hi_b), (0.0, 1.0)]

    def objective(theta):
        try:
            value, grad = problem.loo_objective(*_unpack(theta, corrections))
        except np.linalg.LinAlgError:
            return np.inf, np.zeros_like(theta)
        return value, (grad if corrections else grad[2:])

    result = minimize(objective, start, method="L-BFGS-B", jac=True, bounds=bounds)
    return float(result.fun), np.asarray(result.x, dtype=float)


def _search_task(inputs: tuple, kernel_index: int, start_index: int) -> tuple[float, np.ndarray]:
    """One (kernel, starting point) search of a fit, from the fit's inputs (a worker task)."""
    single_effects, train_pairs, single_variance, pair_variance, root, kernels, corrections = inputs
    problem = _Problem(single_effects, single_variance, train_pairs, pair_variance, root, kernels[kernel_index])
    return _minimize_from(problem, corrections, _starts(problem, corrections)[start_index])


def fit_pair_model(
    single_effects: dict[str, np.ndarray],
    train_pairs: list[tuple[str, str, np.ndarray]],
    *,
    single_variance: dict[str, np.ndarray],
    pair_variance: list[np.ndarray],
    precision: np.ndarray,
    entity_kernels: list[pd.DataFrame] | None = None,
    corrections: bool = True,
) -> PairModelFit:
    """Fit the pair model on training pairs ``(a, b, observed_response)``.

    ``single_variance[e]`` is the per-program variance of single effect d_e (posterior variance if shrunk, sampling
    variance if not) and ``pair_variance[i]`` the per-program sampling variance of training pair i's observed
    response, both in response units; ``precision`` is the pooled Gaussian model's Omega in the same coordinates.
    Hyperparameters minimize the exact leave-one-pair-out squared error from several starting points (ties keep the
    earlier start); with candidate ``entity_kernels`` (over the entities), the kernel of smallest error is kept (ties
    keep the earlier one). ``corrections=False`` fits the shared retention alone (every v_e = 0), the restricted model
    the interpretation compares against."""
    root, inv_root = precision_root(precision)
    single_effects = {e: np.asarray(d, dtype=float) for e, d in single_effects.items()}
    if not train_pairs:
        return PairModelFit(dict(single_effects), 1.0, {}, typical_retention=1.0)
    ents = sorted(single_effects)
    kernels = [None] if entity_kernels is None else []
    for K in entity_kernels or []:
        missing = set(ents) - set(K.index)
        if missing:
            raise ValueError(f"entity kernel lacks {sorted(missing)[:5]}")
        kernels.append(K.loc[ents, ents].to_numpy(dtype=float))
    n_starts = len(STARTS) if corrections else len({s[2] for s in STARTS})
    inputs = (single_effects, list(train_pairs), single_variance, list(pair_variance), root, kernels, corrections)
    tasks = [(inputs, ki, si) for ki in range(len(kernels)) for si in range(n_starts)]
    results = _map(_search_task, tasks)
    best = None  # (value, theta, kernel index), kernels in order and starts in order within each
    for (_, ki, _), (value, theta) in zip(tasks, results):
        if best is None or value < best[0] - TIE_TOLERANCE * abs(best[0]):
            best = (value, theta, ki)
    value, theta, ki = best
    la, lo, s2, rho = _unpack(theta, corrections)
    problem = _Problem(single_effects, single_variance, train_pairs, pair_variance, root, kernels[ki])
    latent, _ = problem.posterior(la, lo, s2, rho)
    c0, v = problem.parameters(latent, la, lo)
    if not corrections:
        v = {}
    # c0 and the along corrections share the retention: entity e keeps c0 + gamma_e of its own effect, so c0 alone
    # is not identified when lambda_along is large. The typical retention c0 + mean gamma_e (over entities in a
    # training pair, gamma_e read in the precision metric) is.
    gamma = []
    for e, x in v.items():
        i = problem.pos[e]
        if problem.has_pair[i]:
            gamma.append(float(x @ problem.D[i]) / max(float(problem.D[i] @ problem.D[i]), 1e-12))
    typical = c0 + (float(np.mean(gamma)) if gamma else 0.0)
    return PairModelFit(dict(single_effects), c0, {e: x @ inv_root for e, x in v.items()}, la, lo, s2, rho,
                        value / (problem.n * problem.p), ki, typical)


def _loco_fold(inputs: tuple, h: int) -> tuple[np.ndarray, dict[str, float]]:
    """Leave-one-combination-out fold h: the model fit without pair h, predicting it (a worker task)."""
    single_effects, pairs, single_variance, pair_variance, precision, entity_kernels, corrections = inputs
    keep = [i for i in range(len(pairs)) if i != h]
    fit = fit_pair_model(single_effects, [pairs[i] for i in keep], single_variance=single_variance,
                         pair_variance=[pair_variance[i] for i in keep], precision=precision,
                         entity_kernels=entity_kernels, corrections=corrections)
    return fit.predict([pairs[h][:2]])[0], fit.hyperparameters()


def loco_pair_predictions(
    single_effects: dict[str, np.ndarray],
    pairs: list[tuple[str, str, np.ndarray]],
    *,
    single_variance: dict[str, np.ndarray],
    pair_variance: list[np.ndarray],
    precision: np.ndarray,
    entity_kernels: list[pd.DataFrame] | None = None,
    corrections: bool = True,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    """Leave-one-combination-out predictions: for each pair, the model fit on all other pairs, hyperparameters
    included, predicting the held-out pair (folds run in parallel). Returns (predictions n x p in response units,
    each fold's ``PairModelFit.hyperparameters()``)."""
    inputs = (single_effects, list(pairs), single_variance, list(pair_variance), precision, entity_kernels,
              corrections)
    results = _map(_loco_fold, [(inputs, h) for h in range(len(pairs))])
    return np.vstack([r[0] for r in results]), [r[1] for r in results]
