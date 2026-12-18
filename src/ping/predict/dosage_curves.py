"""Per-program dose-response sigmoid and interaction-term curve fitting.

Implements D-SPIN's structured dosage-combination equation (STAR Methods of
Jiang et al., "D-SPIN constructs regulatory network models from scRNA-seq
that reveal organizing principles of perturbation response", Cell 2026;
equivalently Sec. 2.17 of the bioRxiv preprint):

    h(c1, c2) = sgm1(c1) + sgm2(c2) + gamma * sgm1(c1) * sgm2(c2)

where c1, c2 are log10-doses and sgm1/sgm2 are per-drug sigmoid dose-response
curves, fit jointly with gamma by one nonlinear least-squares call per
program (``fit_joint_interaction`` below), exactly as D-SPIN's own paper
describes.

**Two disagreeing readings of the interaction term, both from the paper
itself (confirmed identical in both the bioRxiv preprint and the final
published Cell version -- not a preprint typo).** The narrative equation
(Eq. 45 in the published paper, Eq. 76 in the preprint) reads
``gamma * sgm1(c1) * sgm2(c2))``, i.e. beta-scaled if ``sgm`` denotes the full
amplitude-scaled curve (as ``sigmoid()`` below returns). But the actual
fitting equation the paper says was passed to ``scipy.optimize.curve_fit``
(Eq. 46 published / Eq. 77 preprint) is
``alpha + beta1/(1+exp[-kappa1(c1-c*1)]) + beta2/(1+exp[-kappa2(c2-c*2)])
+ gamma/((1+exp[-kappa1(c1-c*1)])(1+exp[-kappa2(c2-c*2)]))`` -- an
*unscaled*-logistic interaction term with no beta1*beta2 factor at all. The
two are genuinely different functions unless beta1=beta2=1. D-SPIN's own
public GitHub repo (github.com/JialongJiang/DSPIN) does not contain this
downstream analysis code (only the core network-inference package), so there
is no ground truth beyond the paper text to resolve this; both readings are
implemented as separate models (suffix ``_unscaled`` for the Eq. 46/77
reading) rather than guessing which one the authors actually ran.
"""

from __future__ import annotations

import warnings

import numpy as np


def log_dose(doses: np.ndarray, floor: float = 1e-6) -> np.ndarray:
    """Log10 dose, replacing non-positive doses with ``floor`` (D-SPIN's convention)."""
    doses = np.asarray(doses, dtype=float)
    return np.log10(np.where(doses <= 0, floor, doses))


def sigmoid(c: np.ndarray, beta: float, kappa: float, c_star: float) -> np.ndarray:
    """Single-drug sigmoid dose-response curve, D-SPIN Eq. 77's per-drug term."""
    with np.errstate(over="ignore"):
        return beta / (1.0 + np.exp(-kappa * (c - c_star)))


def fit_single_drug_sigmoid(doses: np.ndarray, responses: np.ndarray) -> np.ndarray:
    """Fit a sigmoid dose-response curve per program from single-drug dose data.

    ``doses`` is the 1D array of raw (non-log) doses at which a single drug was
    profiled (partner drug held at zero); ``responses`` is the matching
    ``(n_doses, n_programs)`` response matrix. Returns an ``(n_programs, 3)``
    array of fitted ``[beta, kappa, c_star]``. Falls back to a flat
    (``beta=0``) curve, with a warning, for any program whose fit still fails to
    converge within ``maxfev``. ``maxfev`` is 1e6 because a small budget
    silently flattens real dose-dependent modes (e.g. the leading Tacrolimus
    mode on the PBMC dosage basis needs more than 10,000 evaluations).
    """
    from scipy.optimize import curve_fit

    c = log_dose(doses)
    c_range = float(np.ptp(c)) or 1.0
    n_programs = responses.shape[1]
    params = np.empty((n_programs, 3), dtype=float)
    c_star0 = float(np.median(c))
    for program_idx in range(n_programs):
        y = responses[:, program_idx]
        beta0 = float(y[np.argmax(np.abs(y))]) if np.any(y) else 1.0
        try:
            fitted, _ = curve_fit(
                sigmoid,
                c,
                y,
                p0=[beta0, 1.0, c_star0],
                bounds=(
                    [-np.inf, 1e-3, c.min() - c_range],
                    [np.inf, np.inf, c.max() + c_range],
                ),
                maxfev=1_000_000,
            )
        except (RuntimeError, ValueError) as exc:
            warnings.warn(f"fit_single_drug_sigmoid: program {program_idx} did not converge ({exc}); "
                          "using a flat beta=0 curve", RuntimeWarning, stacklevel=2)
            fitted = np.array([0.0, 1.0, c_star0])
        params[program_idx] = fitted
    return params


def evaluate_sigmoid(doses: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Evaluate per-program sigmoids at raw ``doses``.

    ``params`` is ``(n_programs, 3)`` as returned by ``fit_single_drug_sigmoid``.
    Returns ``(n_doses, n_programs)``.
    """
    c = log_dose(doses)
    n_programs = params.shape[0]
    return np.stack(
        [sigmoid(c, *params[program_idx]) for program_idx in range(n_programs)],
        axis=1,
    )


def _joint_model_beta_scaled(xdata, alpha, beta1, kappa1, c_star1, beta2, kappa2, c_star2, gamma):
    """Eq. 45/76's narrative interaction term: gamma * sgm1 * sgm2 (beta-scaled)."""
    c1, c2 = xdata
    # curve_fit's parameter search transiently visits large kappa/beta/gamma
    # values, which can overflow float64 in intermediate products (not just
    # the exp() calls) -- suppress across the whole expression, not just exp.
    with np.errstate(over="ignore", invalid="ignore"):
        s1 = beta1 / (1.0 + np.exp(-kappa1 * (c1 - c_star1)))
        s2 = beta2 / (1.0 + np.exp(-kappa2 * (c2 - c_star2)))
        return alpha + s1 + s2 + gamma * s1 * s2


def _joint_model_unscaled(xdata, alpha, beta1, kappa1, c_star1, beta2, kappa2, c_star2, gamma):
    """Eq. 46/77's literal fitting equation: interaction term has no beta1*beta2 factor."""
    c1, c2 = xdata
    with np.errstate(over="ignore", invalid="ignore"):
        denom1 = 1.0 + np.exp(-kappa1 * (c1 - c_star1))
        denom2 = 1.0 + np.exp(-kappa2 * (c2 - c_star2))
        return alpha + beta1 / denom1 + beta2 / denom2 + gamma / (denom1 * denom2)


_JOINT_MODELS = {
    "beta_scaled": _joint_model_beta_scaled,
    "unscaled": _joint_model_unscaled,
}


def fit_joint_interaction(
    dose1: np.ndarray,
    dose2: np.ndarray,
    responses: np.ndarray,
    variant: str = "unscaled",
    init_params1: np.ndarray | None = None,
    init_params2: np.ndarray | None = None,
) -> np.ndarray:
    """Joint 8-parameter nonlinear fit of D-SPIN's literal fitting equation.

    Fits ``alpha``, ``beta1``, ``kappa1``, ``c_star1``, ``beta2``, ``kappa2``,
    ``c_star2``, and ``gamma`` all together with one ``scipy.optimize.curve_fit``
    call per program, matching the paper's own description ("For each
    program, we fit the following equations from the response h(n) learned
    by D-SPIN. ... The fitting was implemented with scipy.optimize.curve_fit").
    This lets combo-condition data inform the single-drug sigmoid shape
    parameters too, not just the interaction coefficient.

    ``dose1``/``dose2``/``responses`` should include *all* training points --
    both single-drug marginal doses (partner at zero, including the shared
    zero-dose control) and any combo-condition doses -- matching the paper's
    "trained ... on these combination conditions together with all the
    single-drug dosage response data, activated control, and resting control
    data." ``responses`` is ``(n_points, n_programs)``.

    ``variant`` selects which of the paper's two disagreeing readings of the
    interaction term to fit (see module docstring): ``"unscaled"`` (Eq.
    46/77, the literal fitting equation) or ``"beta_scaled"`` (Eq. 45/76, the
    narrative phrasing).

    ``init_params1``/``init_params2``, if given, are ``(n_programs, 3)``
    ``[beta, kappa, c_star]`` arrays (e.g. from ``fit_single_drug_sigmoid`` on
    the marginal data alone) used only to seed ``curve_fit``'s initial guess
    -- this does not constrain the joint fit, which remains free to move away
    from them once the combo data is included.

    Returns ``(n_programs, 8)``: ``[alpha, beta1, kappa1, c_star1, beta2,
    kappa2, c_star2, gamma]``. Falls back to a flat, zero-interaction guess
    for any program whose joint fit fails to converge.
    """
    from scipy.optimize import curve_fit

    if variant not in _JOINT_MODELS:
        raise ValueError(f"variant must be one of {sorted(_JOINT_MODELS)}, got {variant!r}")
    model_fn = _JOINT_MODELS[variant]

    c1 = log_dose(dose1)
    c2 = log_dose(dose2)
    c1_range = float(np.ptp(c1)) or 1.0
    c2_range = float(np.ptp(c2)) or 1.0
    c1_star0_default = float(np.median(c1))
    c2_star0_default = float(np.median(c2))
    n_programs = responses.shape[1]
    params = np.empty((n_programs, 8), dtype=float)

    bounds_lo = [-np.inf, -np.inf, 1e-3, c1.min() - c1_range, -np.inf, 1e-3, c2.min() - c2_range, -np.inf]
    bounds_hi = [np.inf, np.inf, np.inf, c1.max() + c1_range, np.inf, np.inf, c2.max() + c2_range, np.inf]

    for program_idx in range(n_programs):
        y = responses[:, program_idx]
        if init_params1 is not None and init_params2 is not None:
            beta1_0, kappa1_0, c_star1_0 = init_params1[program_idx]
            beta2_0, kappa2_0, c_star2_0 = init_params2[program_idx]
        else:
            beta0 = float(y[np.argmax(np.abs(y))]) if np.any(y) else 1.0
            beta1_0 = beta2_0 = beta0
            kappa1_0 = kappa2_0 = 1.0
            c_star1_0 = c1_star0_default
            c_star2_0 = c2_star0_default
        p0 = [0.0, beta1_0, kappa1_0, c_star1_0, beta2_0, kappa2_0, c_star2_0, 0.0]
        fallback = np.array([0.0, beta1_0, kappa1_0, c_star1_0, beta2_0, kappa2_0, c_star2_0, 0.0])
        try:
            fitted, _ = curve_fit(
                model_fn, (c1, c2), y, p0=p0, bounds=(bounds_lo, bounds_hi), maxfev=20000,
            )
        except (RuntimeError, ValueError) as exc:
            warnings.warn(f"fit_joint_interaction: program {program_idx} did not converge ({exc}); "
                          "keeping the initial parameters", RuntimeWarning, stacklevel=2)
            fitted = fallback
        params[program_idx] = fitted
    return params


def evaluate_joint_interaction(
    dose1: np.ndarray,
    dose2: np.ndarray,
    params: np.ndarray,
    variant: str = "unscaled",
) -> np.ndarray:
    """Evaluate the joint-fit equation (see ``fit_joint_interaction``) at raw dose pairs.

    ``params`` is ``(n_programs, 8)`` as returned by ``fit_joint_interaction``
    with the matching ``variant``. Returns ``(n_rows, n_programs)``.
    """
    if variant not in _JOINT_MODELS:
        raise ValueError(f"variant must be one of {sorted(_JOINT_MODELS)}, got {variant!r}")
    model_fn = _JOINT_MODELS[variant]
    c1 = log_dose(dose1)
    c2 = log_dose(dose2)
    n_programs = params.shape[0]
    return np.stack(
        [model_fn((c1, c2), *params[program_idx]) for program_idx in range(n_programs)],
        axis=1,
    )
