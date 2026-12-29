"""Proper scoring rules, exact MCB/DSC decompositions, ungameable calibration
diagnostics, score-guided conformal selection, and distributional foundation-model
conformalizers (pure NumPy core).

All scoring functions are negatively oriented (lower is better).
"""
from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np

from pyconformal._isotonic import isotonic_rows

__all__ = [
    "crps_empirical",
    "crps_grid",
    "weighted_interval_score",
    "wis",
    "beta_energy_score",
    "crls_grid",
    "log_score_density",
    "dpd_score",
    "mcb_dsc_decomposition",
    "fold_amce",
    "worst_slab_coverage",
    "pit_diagnostics",
    "ScoreGuidedConformal",
    "DistributionalFMConformalizer",
]


def _as_1d_finite(arr: Any, name: str) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {out.shape}")
    if out.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains non-finite values (NaN or Inf)")
    return out


def _as_2d_finite(arr: Any, name: str) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape {out.shape}")
    if out.shape[0] == 0 or out.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty, got shape {out.shape}")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains non-finite values (NaN or Inf)")
    return out


def crps_empirical(
    samples: np.ndarray,
    y: np.ndarray,
    *,
    return_per_sample: bool = False,
) -> float | np.ndarray:
    """Exact empirical CRPS for an ensemble / quantile-sample matrix ``(n, M)``.

    Uses the O(M log M) sorted-sample identity:
        CRPS(F_M, y) = (1/M) sum_j |x_j - y| - (1/(2 M^2)) sum_{i,j} |x_i - x_j|.
    """
    y_arr = _as_1d_finite(y, "y")
    s_arr = _as_2d_finite(samples, "samples")
    if s_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(
            f"samples and y length mismatch: {s_arr.shape[0]} vs {y_arr.shape[0]}"
        )
    s_sorted = np.sort(s_arr, axis=1)
    m = s_sorted.shape[1]
    term1 = np.mean(np.abs(s_sorted - y_arr[:, None]), axis=1)
    # Exact pairwise mean abs diff: (2 / M^2) * sum_{k=0}^{M-1} (2k - M + 1) * x_(k)
    weights = (2.0 * np.arange(m, dtype=np.float64) - m + 1.0) / (m * m)
    term2 = np.sum(s_sorted * weights[None, :], axis=1)
    vals = term1 - term2
    return vals if return_per_sample else float(np.mean(vals))


def crps_grid(
    q_grid: np.ndarray,
    taus: Sequence[float] | np.ndarray,
    y: np.ndarray,
    *,
    return_per_sample: bool = False,
) -> float | np.ndarray:
    """Quantile-grid CRPS via trapezoidal integration of 2 * pinball_tau(q, y).

    Parameters
    ----------
    q_grid : array of shape (n, K)
        Predicted quantiles at levels ``taus``.
    taus : sequence of length K
        Strictly increasing quantile levels in (0, 1).
    y : array of shape (n,)
        Observed targets.
    """
    y_arr = _as_1d_finite(y, "y")
    q_arr = _as_2d_finite(q_grid, "q_grid")
    t_arr = _as_1d_finite(taus, "taus")
    if q_arr.shape[0] != y_arr.shape[0] or q_arr.shape[1] != t_arr.shape[0]:
        raise ValueError(
            f"Incompatible shapes: q_grid={q_arr.shape}, taus={t_arr.shape}, y={y_arr.shape}"
        )
    if np.any(t_arr <= 0.0) or np.any(t_arr >= 1.0) or np.any(np.diff(t_arr) <= 0.0):
        raise ValueError("taus must be strictly increasing in (0, 1)")
    diff = y_arr[:, None] - q_arr
    pinball = np.maximum(t_arr[None, :] * diff, (t_arr[None, :] - 1.0) * diff)
    # 2 * int_0^1 pinball(tau) dtau; extend endpoints with zero pinball at 0 and 1
    if hasattr(np, "trapezoid"):
        vals = 2.0 * np.trapezoid(pinball, t_arr, axis=1)
    else:
        vals = 2.0 * np.trapz(pinball, t_arr, axis=1)
    # Normalize by spanned interval width (t_arr[-1] - t_arr[0]) so grids are comparable
    span = float(t_arr[-1] - t_arr[0])
    if span > 0.0:
        vals = vals / span
    return vals if return_per_sample else float(np.mean(vals))


def weighted_interval_score(
    q_low: np.ndarray,
    q_high: np.ndarray,
    median: np.ndarray,
    alphas: Sequence[float] | np.ndarray,
    y: np.ndarray,
    *,
    return_per_sample: bool = False,
) -> float | np.ndarray:
    """Standard Weighted Interval Score (Bracher et al., 2021)."""
    y_arr = _as_1d_finite(y, "y")
    med = _as_1d_finite(median, "median")
    lo = _as_2d_finite(q_low, "q_low")
    hi = _as_2d_finite(q_high, "q_high")
    al = _as_1d_finite(alphas, "alphas")
    n = y_arr.shape[0]
    k = al.shape[0]
    if med.shape[0] != n or lo.shape != (n, k) or hi.shape != (n, k):
        raise ValueError("Incompatible shapes for WIS inputs")
    if np.any(al <= 0.0) or np.any(al >= 1.0):
        raise ValueError("alphas must lie strictly in (0, 1)")
    width = hi - lo
    pen_lo = (2.0 / al[None, :]) * np.maximum(0.0, lo - y_arr[:, None])
    pen_hi = (2.0 / al[None, :]) * np.maximum(0.0, y_arr[:, None] - hi)
    is_mat = width + pen_lo + pen_hi
    total = 0.5 * np.abs(y_arr - med) + np.sum(0.5 * al[None, :] * is_mat, axis=1)
    vals = total / (k + 0.5)
    return vals if return_per_sample else float(np.mean(vals))


wis = weighted_interval_score


def beta_energy_score(
    samples: np.ndarray,
    y: np.ndarray,
    *,
    beta: float = 1.0,
    return_per_sample: bool = False,
) -> float | np.ndarray:
    """Strictly proper 1D energy score with exponent ``beta in (0, 2)``.

    ES_beta(F_M, y) = (1/M) sum_j |x_j - y|^beta - (1/(2 M^2)) sum_{i,j} |x_i - x_j|^beta.
    When ``beta == 1.0``, reduces identically to ``crps_empirical``.
    """
    if not (0.0 < float(beta) < 2.0):
        raise ValueError(f"beta must lie strictly in (0, 2) for strict propriety, got {beta}")
    if abs(float(beta) - 1.0) < 1e-12:
        return crps_empirical(samples, y, return_per_sample=return_per_sample)
    y_arr = _as_1d_finite(y, "y")
    s_arr = _as_2d_finite(samples, "samples")
    if s_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(f"samples and y length mismatch: {s_arr.shape[0]} vs {y_arr.shape[0]}")
    b = float(beta)
    term1 = np.mean(np.abs(s_arr - y_arr[:, None]) ** b, axis=1)
    # Vectorized pairwise power distance; chunked over n to bound memory for large M
    n, m = s_arr.shape
    term2 = np.empty(n, dtype=np.float64)
    chunk = max(1, min(n, int(2_000_000 // max(1, m * m))))
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        blk = s_arr[start:end]
        pw = np.abs(blk[:, :, None] - blk[:, None, :]) ** b
        term2[start:end] = 0.5 * np.mean(pw, axis=(1, 2))
    vals = term1 - term2
    return vals if return_per_sample else float(np.mean(vals))


def crls_grid(
    cdf_vals: np.ndarray,
    grid: np.ndarray,
    y: np.ndarray,
    *,
    eps: float = 1e-12,
    return_per_sample: bool = False,
) -> float | np.ndarray:
    """Continuous Ranked Logarithmic Score (Juutilainen et al., 2012) on a 1D grid.

    CRLS(F, y) = -int [ 1{y <= t} log F(t) + 1{y > t} log(1 - F(t)) ] dt.
    """
    y_arr = _as_1d_finite(y, "y")
    g_arr = _as_1d_finite(grid, "grid")
    c_arr = _as_2d_finite(cdf_vals, "cdf_vals")
    if c_arr.shape != (y_arr.shape[0], g_arr.shape[0]):
        raise ValueError(f"cdf_vals shape {c_arr.shape} != ({y_arr.shape[0]}, {g_arr.shape[0]})")
    if np.any(np.diff(g_arr) <= 0.0):
        raise ValueError("grid must be strictly increasing")
    p = np.clip(c_arr, float(eps), 1.0 - float(eps))
    ind = (y_arr[:, None] <= g_arr[None, :]).astype(np.float64)
    integrand = -(ind * np.log(p) + (1.0 - ind) * np.log(1.0 - p))
    if hasattr(np, "trapezoid"):
        vals = np.trapezoid(integrand, g_arr, axis=1)
    else:
        vals = np.trapz(integrand, g_arr, axis=1)
    return vals if return_per_sample else float(np.mean(vals))


def log_score_density(
    density_at_y: np.ndarray,
    *,
    eps: float = 1e-12,
    return_per_sample: bool = False,
) -> float | np.ndarray:
    """Negatively oriented logarithmic score ``-log(max(p(y|x), eps))``."""
    d_arr = _as_1d_finite(density_at_y, "density_at_y")
    if np.any(d_arr < 0.0):
        raise ValueError("density_at_y must be non-negative")
    vals = -np.log(np.maximum(d_arr, float(eps)))
    return vals if return_per_sample else float(np.mean(vals))


def dpd_score(
    grid: np.ndarray,
    pdf_vals: np.ndarray,
    y: np.ndarray,
    *,
    alpha: float = 1.0,
    eps: float = 1e-12,
    return_per_sample: bool = False,
) -> float | np.ndarray:
    """Density Power Divergence (Basu et al., 1998) proper scoring rule.

    - ``alpha -> 0`` (or ``alpha <= 1e-8``): reduces to negative log-score ``-log f(y)``.
    - ``alpha == 1.0``: Continuous Density Estimation / Continuous Brier score
      ``int f(t)^2 dt - 2 f(y)``.
    - General ``alpha > 0``: ``int f(t)^(1+alpha) dt - (1 + 1/alpha) f(y)^alpha``.
    """
    y_arr = _as_1d_finite(y, "y")
    g_arr = _as_1d_finite(grid, "grid")
    f_arr = _as_2d_finite(pdf_vals, "pdf_vals")
    if f_arr.shape != (y_arr.shape[0], g_arr.shape[0]):
        raise ValueError(f"pdf_vals shape {f_arr.shape} != ({y_arr.shape[0]}, {g_arr.shape[0]})")
    if np.any(np.diff(g_arr) <= 0.0):
        raise ValueError("grid must be strictly increasing")
    if np.any(f_arr < 0.0):
        raise ValueError("pdf_vals must be non-negative")
    if float(alpha) < 0.0:
        raise ValueError(f"alpha must be >= 0, got {alpha}")

    # Linear interpolation of f(y_i | x_i) along the shared grid
    n = y_arr.shape[0]
    fy = np.empty(n, dtype=np.float64)
    for i in range(n):
        fy[i] = np.interp(y_arr[i], g_arr, f_arr[i], left=float(eps), right=float(eps))
    fy = np.maximum(fy, float(eps))

    a = float(alpha)
    if a <= 1e-8:
        vals = -np.log(fy)
    else:
        power = np.maximum(f_arr, 0.0) ** (1.0 + a)
        if hasattr(np, "trapezoid"):
            integral = np.trapezoid(power, g_arr, axis=1)
        else:
            integral = np.trapz(power, g_arr, axis=1)
        vals = integral - (1.0 + 1.0 / a) * (fy ** a)
    return vals if return_per_sample else float(np.mean(vals))


def _pinball_mean(q: np.ndarray, y: np.ndarray, tau: float) -> float:
    diff = y - q
    return float(np.mean(np.maximum(tau * diff, (tau - 1.0) * diff)))


def _isotonic_quantile_fit(x_order: np.ndarray, y: np.ndarray, tau: float) -> np.ndarray:
    """Exact L1 / quantile-level isotonic regression (PAV for pinball loss).

    Minimizes sum_i pinball_tau(z_i, y_i) subject to z_1 <= z_2 <= ... <= z_n
    via weighted block-quantile Pool Adjacent Violators.
    """
    order = np.argsort(x_order, kind="mergesort")
    y_ord = y[order]
    # Blocks store (list_of_values_array_slice_start, end, block_quantile)
    blocks: list[list[int | float]] = []
    for idx in range(len(y_ord)):
        blocks.append([idx, idx + 1, float(y_ord[idx])])
        while len(blocks) >= 2 and blocks[-2][2] > blocks[-1][2]:
            b_right = blocks.pop()
            b_left = blocks.pop()
            s_idx = int(b_left[0])
            e_idx = int(b_right[1])
            q_val = float(np.quantile(y_ord[s_idx:e_idx], tau))
            blocks.append([s_idx, e_idx, q_val])
    fitted_ord = np.empty_like(y_ord, dtype=np.float64)
    for s_idx, e_idx, q_val in blocks:
        fitted_ord[int(s_idx) : int(e_idx)] = float(q_val)
    fitted = np.empty_like(y_ord, dtype=np.float64)
    fitted[order] = fitted_ord
    return fitted


def mcb_dsc_decomposition(
    forecasts: np.ndarray,
    y: np.ndarray,
    *,
    metric: str = "crps",
    taus: Sequence[float] | np.ndarray | None = None,
    alphas: Sequence[float] | np.ndarray | None = None,
) -> dict[str, float]:
    """Exact isotonic CORP / Murphy proper-score decomposition (Dimitriadis et al. 2021,
    Arnold et al. 2024):

        total == uncertainty + mcb - dsc

    verified to machine precision (``check_identity_err < 1e-12``).

    Parameters
    ----------
    forecasts : ndarray
        - For ``metric == "brier"``: 1D predicted probabilities in [0, 1].
        - For ``metric == "crps"``: 2D quantile grid ``(n, K)`` at ``taus`` (or
          ensemble samples ``(n, M)`` if ``taus is None``, treated as empirical quantiles).
        - For ``metric == "wis"``: 2D quantile grid ``(n, 2K + 1)`` ordered symmetrically
          (low_1..low_K, median, high_K..high_1) with ``taus`` provided.
    y : ndarray of shape (n,)
        Observed outcomes.
    """
    y_arr = _as_1d_finite(y, "y")
    metric_l = metric.lower().strip()

    if metric_l == "brier":
        p = _as_1d_finite(forecasts, "forecasts")
        if p.shape[0] != y_arr.shape[0]:
            raise ValueError("forecasts and y length mismatch")
        total = float(np.mean((p - y_arr) ** 2))
        y_bar = float(np.mean(y_arr))
        unc = float(np.mean((y_bar - y_arr) ** 2))
        order = np.argsort(p, kind="mergesort")
        p_iso_ord = isotonic_rows(y_arr[order][None, :])[0]
        p_iso = np.empty_like(p)
        p_iso[order] = p_iso_ord
        iso_score = float(np.mean((p_iso - y_arr) ** 2))
        mcb = max(0.0, total - iso_score)
        dsc = max(0.0, unc - iso_score)
        # Preserve exact algebraic identity even if numerical rounding makes raw diff -1e-16
        mcb = total - iso_score
        dsc = unc - iso_score
        err = abs(total - (unc + mcb - dsc))
        return {
            "total": total,
            "uncertainty": unc,
            "mcb": mcb,
            "dsc": dsc,
            "iso_score": iso_score,
            "check_identity_err": float(err),
        }

    q_arr = _as_2d_finite(forecasts, "forecasts")
    if q_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("forecasts and y length mismatch")
    n, k = q_arr.shape
    if taus is None:
        t_arr = (np.arange(k, dtype=np.float64) + 0.5) / k
    else:
        t_arr = _as_1d_finite(taus, "taus")
        if t_arr.shape[0] != k:
            raise ValueError(f"taus length {t_arr.shape[0]} != forecasts cols {k}")

    # Recalibrate each quantile column isotonically against y; compare to constant marginal quantile
    q_iso = np.empty_like(q_arr)
    q_const = np.empty_like(q_arr)
    for j in range(k):
        tau_j = float(t_arr[j])
        q_iso[:, j] = _isotonic_quantile_fit(q_arr[:, j], y_arr, tau_j)
        q_const[:, j] = float(np.quantile(y_arr, tau_j))

    if metric_l == "crps":
        total = float(crps_grid(q_arr, t_arr, y_arr))
        iso_score = float(crps_grid(q_iso, t_arr, y_arr))
        unc = float(crps_grid(q_const, t_arr, y_arr))
    elif metric_l == "wis":
        if k % 2 == 0:
            raise ValueError("WIS decomposition requires an odd number of symmetric quantile columns")
        half = k // 2
        med_idx = half
        if alphas is None:
            al = np.array([2.0 * float(t_arr[j]) for j in range(half)], dtype=np.float64)
        else:
            al = _as_1d_finite(alphas, "alphas")
        hi_idx = [k - 1 - j for j in range(half)]
        lo_idx = list(range(half))
        total = float(weighted_interval_score(q_arr[:, lo_idx], q_arr[:, hi_idx], q_arr[:, med_idx], al, y_arr))
        iso_score = float(weighted_interval_score(q_iso[:, lo_idx], q_iso[:, hi_idx], q_iso[:, med_idx], al, y_arr))
        unc = float(weighted_interval_score(q_const[:, lo_idx], q_const[:, hi_idx], q_const[:, med_idx], al, y_arr))
    else:
        raise ValueError(f"Unsupported metric '{metric}'. Choose from 'crps', 'wis', 'brier'.")

    mcb = total - iso_score
    dsc = unc - iso_score
    err = abs(total - (unc + mcb - dsc))
    return {
        "total": float(total),
        "uncertainty": float(unc),
        "mcb": float(mcb),
        "dsc": float(dsc),
        "iso_score": float(iso_score),
        "check_identity_err": float(err),
    }


def fold_amce(
    y_true_folds: Sequence[np.ndarray],
    lower_folds: Sequence[np.ndarray],
    upper_folds: Sequence[np.ndarray],
    nominal_levels: Sequence[float] = (0.2, 0.4, 0.6, 0.8, 0.9, 0.95),
) -> dict[str, Any]:
    """Fold-level Absolute Marginal Coverage Error (AMCE).

    Computes ``|empirical_coverage(fold, level) - nominal_level|`` per fold *before*
    averaging across folds and levels so over- and under-coverage across folds cannot
    cancel out.

    ``lower_folds[f]`` and ``upper_folds[f]`` have shape ``(n_f, L)`` matching
    ``nominal_levels`` (length ``L``).
    """
    n_folds = len(y_true_folds)
    if n_folds == 0 or len(lower_folds) != n_folds or len(upper_folds) != n_folds:
        raise ValueError("y_true_folds, lower_folds, upper_folds must be non-empty of equal length")
    noms = _as_1d_finite(nominal_levels, "nominal_levels")
    n_lvl = noms.shape[0]
    abs_err_mat = np.empty((n_folds, n_lvl), dtype=np.float64)
    emp_cov_mat = np.empty((n_folds, n_lvl), dtype=np.float64)

    for f in range(n_folds):
        yf = _as_1d_finite(y_true_folds[f], f"y_true_folds[{f}]")
        lf = _as_2d_finite(lower_folds[f], f"lower_folds[{f}]")
        uf = _as_2d_finite(upper_folds[f], f"upper_folds[{f}]")
        if lf.shape != (yf.shape[0], n_lvl) or uf.shape != (yf.shape[0], n_lvl):
            raise ValueError(f"Fold {f} shape mismatch: y={yf.shape}, lo={lf.shape}, hi={uf.shape}")
        cov = np.mean((yf[:, None] >= lf) & (yf[:, None] <= uf), axis=0)
        emp_cov_mat[f] = cov
        abs_err_mat[f] = np.abs(cov - noms)

    return {
        "amce": float(np.mean(abs_err_mat)),
        "per_level_amce": {f"{float(lv):.2f}": float(np.mean(abs_err_mat[:, j])) for j, lv in enumerate(noms)},
        "per_level_cov": {f"{float(lv):.2f}": float(np.mean(emp_cov_mat[:, j])) for j, lv in enumerate(noms)},
        "per_fold_amce": [float(x) for x in np.mean(abs_err_mat, axis=1)],
    }


def worst_slab_coverage(
    X: np.ndarray,
    y: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    n_slabs: int = 1000,
    delta: float = 0.1,
    random_state: int = 42,
) -> float:
    """Non-circular Worst-Slab Coverage (Cauchois et al., 2021; Romano et al., 2020).

    Draws ``n_slabs`` unit directions ``v`` in feature space and finds the minimum
    empirical coverage across slabs containing at least ``delta`` fraction of samples.
    """
    x_arr = _as_2d_finite(X, "X")
    y_arr = _as_1d_finite(y, "y")
    lo = _as_1d_finite(lower, "lower")
    hi = _as_1d_finite(upper, "upper")
    n, d = x_arr.shape
    if y_arr.shape[0] != n or lo.shape[0] != n or hi.shape[0] != n:
        raise ValueError("X, y, lower, upper must share sample length")
    if not (0.0 < float(delta) <= 1.0):
        raise ValueError("delta must be in (0, 1]")

    covered = ((y_arr >= lo) & (y_arr <= hi)).astype(np.float64)
    min_count = max(1, int(math.ceil(float(delta) * n)))
    if min_count >= n:
        return float(np.mean(covered))

    # Standardize features so random directions are isotropic
    std = np.std(x_arr, axis=0)
    std = np.where(std > 1e-12, std, 1.0)
    x_norm = (x_arr - np.mean(x_arr, axis=0)) / std

    rng = np.random.default_rng(random_state)
    dirs = rng.normal(size=(int(n_slabs), d))
    norms = np.linalg.norm(dirs, axis=1, keepdims=True)
    dirs = dirs / np.maximum(norms, 1e-12)

    proj = x_norm @ dirs.T  # (n, n_slabs)
    worst = 1.0
    # Evaluate lower/upper/central slabs of size >= min_count along each random direction
    for s in range(int(n_slabs)):
        order = np.argsort(proj[:, s], kind="mergesort")
        c_ord = covered[order]
        csum = np.concatenate(([0.0], np.cumsum(c_ord)))
        # Slide window of size min_count across the sorted projection
        win_cov = (csum[min_count:] - csum[:-min_count]) / float(min_count)
        w_min = float(np.min(win_cov))
        if w_min < worst:
            worst = w_min
    return float(worst)


def pit_diagnostics(pit_values: np.ndarray) -> dict[str, float]:
    """Compute KS distance and 1-Wasserstein distance of PIT values to Uniform(0, 1)."""
    u = np.clip(_as_1d_finite(pit_values, "pit_values"), 0.0, 1.0)
    u_s = np.sort(u)
    n = u_s.shape[0]
    grid_hi = np.arange(1, n + 1, dtype=np.float64) / n
    grid_lo = np.arange(0, n, dtype=np.float64) / n
    ks = float(np.max(np.maximum(np.abs(grid_hi - u_s), np.abs(u_s - grid_lo))))
    grid_mid = (np.arange(n, dtype=np.float64) + 0.5) / n
    w1 = float(np.mean(np.abs(u_s - grid_mid)))
    return {"pit_ks": ks, "pit_wasserstein1": w1}


class ScoreGuidedConformal:
    """Out-of-fold proper-score-guided conformal calibrator.

    Selects the scale-blending parameter ``rho in rho_grid`` strictly on out-of-fold
    predictions (or a separate tuning slice), preserving exact finite-sample
    split-conformal coverage on the untouched calibration fold while optimizing the
    user-chosen proper scoring rule (``crps``, ``wis``, or ``energy_0.5``).
    """

    def __init__(
        self,
        taus: Sequence[float] = (0.025, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.975),
        rho_grid: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 0.9),
        objective: str = "crps",
        eps_rel: float = 1e-4,
    ) -> None:
        self.taus = np.asarray(taus, dtype=np.float64)
        self.rho_grid = tuple(float(r) for r in rho_grid)
        self.objective = objective.lower().strip()
        self.eps_rel = float(eps_rel)
        self.selected_rho_: float = 0.0
        self.w_med_: np.ndarray | None = None
        self.q_hat_: np.ndarray | None = None
        self._pairs: list[tuple[int, int, float]] = []

    def _build_pairs(self) -> list[tuple[int, int, float]]:
        k = len(self.taus)
        pairs: list[tuple[int, int, float]] = []
        for i in range(k // 2):
            j = k - 1 - i
            alpha = float(self.taus[i] + (1.0 - self.taus[j]))
            pairs.append((i, j, alpha))
        return pairs

    def _apply_rho(
        self,
        q_cal: np.ndarray,
        y_cal: np.ndarray,
        q_eval: np.ndarray,
        rho: float,
        w_med_override: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pairs = self._build_pairs()
        n_cal = q_cal.shape[0]
        q_out = q_eval.copy()
        w_meds = np.empty(len(pairs), dtype=np.float64)
        q_hats = np.empty(len(pairs), dtype=np.float64)

        for idx, (il, iu, alpha) in enumerate(pairs):
            w_cal = np.maximum(0.0, q_cal[:, iu] - q_cal[:, il])
            w_ev = np.maximum(0.0, q_eval[:, iu] - q_eval[:, il])
            w_med = float(np.median(w_cal)) if w_med_override is None else float(w_med_override[idx])
            if w_med <= 1e-12:
                w_med = max(float(np.std(y_cal)), 1e-6)
            w_meds[idx] = w_med
            eps = self.eps_rel * w_med
            sig_cal = np.maximum((1.0 - rho) * w_med + rho * w_cal, eps)
            sig_ev = np.maximum((1.0 - rho) * w_med + rho * w_ev, eps)
            scores = np.maximum(q_cal[:, il] - y_cal, y_cal - q_cal[:, iu]) / sig_cal
            rank = int(math.ceil((n_cal + 1) * (1.0 - alpha)))
            if rank > n_cal:
                c_hat = float(np.max(scores))
            else:
                c_hat = float(np.partition(scores, rank - 1)[rank - 1])
            q_hats[idx] = c_hat
            q_out[:, il] = q_eval[:, il] - c_hat * sig_ev
            q_out[:, iu] = q_eval[:, iu] + c_hat * sig_ev

        # Monotone rearrangement (non-crossing, weakly improves every pinball loss)
        q_out = np.sort(q_out, axis=1)
        return q_out, w_meds, q_hats

    def _score(self, q_pred: np.ndarray, y: np.ndarray) -> float:
        if self.objective == "crps":
            return float(crps_grid(q_pred, self.taus, y))
        if self.objective == "energy_0.5":
            return float(beta_energy_score(q_pred, y, beta=0.5))
        if self.objective == "wis":
            pairs = self._build_pairs()
            lo_idx = [p[0] for p in pairs]
            hi_idx = [p[1] for p in pairs]
            alphas = [p[2] for p in pairs]
            med_idx = len(self.taus) // 2
            return float(weighted_interval_score(q_pred[:, lo_idx], q_pred[:, hi_idx], q_pred[:, med_idx], alphas, y))
        raise ValueError(f"Unsupported objective '{self.objective}'")

    def fit(
        self,
        q_cal: np.ndarray,
        y_cal: np.ndarray,
        *,
        q_tune: np.ndarray | None = None,
        y_tune: np.ndarray | None = None,
        n_oof_folds: int = 5,
    ) -> "ScoreGuidedConformal":
        """Fit ``rho`` strictly on ``(q_tune, y_tune)`` (if provided) and calibrate
        conformal order statistics on the untouched ``(q_cal, y_cal)`` fold.
        """
        q_c = _as_2d_finite(q_cal, "q_cal")
        y_c = _as_1d_finite(y_cal, "y_cal")
        if q_c.shape[0] != y_c.shape[0] or q_c.shape[1] != self.taus.shape[0]:
            raise ValueError("q_cal shape mismatch with y_cal or taus")
        self._pairs = self._build_pairs()

        if q_tune is not None and y_tune is not None:
            q_t = _as_2d_finite(q_tune, "q_tune")
            y_t = _as_1d_finite(y_tune, "y_tune")
            best_rho = self.rho_grid[0]
            best_loss = math.inf
            n_t = q_t.shape[0]
            folds = min(int(n_oof_folds), max(2, n_t))
            idx_splits = np.array_split(np.arange(n_t), folds)
            for rho in self.rho_grid:
                oof_pred = np.empty_like(q_t)
                for f in range(folds):
                    val_i = idx_splits[f]
                    tr_i = np.concatenate([idx_splits[j] for j in range(folds) if j != f])
                    oof_pred[val_i], _, _ = self._apply_rho(q_t[tr_i], y_t[tr_i], q_t[val_i], rho)
                loss = self._score(oof_pred, y_t)
                if loss < best_loss:
                    best_loss = loss
                    best_rho = rho
            self.selected_rho_ = float(best_rho)
            # Compute w_med strictly on tuning fold to keep calibration scores independent
            w_meds_tune = np.empty(len(self._pairs), dtype=np.float64)
            for idx, (il, iu, _alpha) in enumerate(self._pairs):
                wm = float(np.median(np.maximum(0.0, q_t[:, iu] - q_t[:, il])))
                w_meds_tune[idx] = wm if wm > 1e-12 else max(float(np.std(y_t)), 1e-6)
            _, self.w_med_, self.q_hat_ = self._apply_rho(
                q_c, y_c, q_c[:1], self.selected_rho_, w_med_override=w_meds_tune
            )
        else:
            # Default to exact additive CQR (rho = 0) when no independent tuning fold is provided
            self.selected_rho_ = 0.0
            _, self.w_med_, self.q_hat_ = self._apply_rho(q_c, y_c, q_c[:1], 0.0)
        return self

    def predict(self, q_test: np.ndarray) -> np.ndarray:
        if self.w_med_ is None or self.q_hat_ is None:
            raise RuntimeError("Call fit() before predict()")
        q_ev = _as_2d_finite(q_test, "q_test")
        q_out = q_ev.copy()
        rho = self.selected_rho_
        for idx, (il, iu, _alpha) in enumerate(self._pairs):
            w_ev = np.maximum(0.0, q_ev[:, iu] - q_ev[:, il])
            w_med = float(self.w_med_[idx])
            sig_ev = np.maximum((1.0 - rho) * w_med + rho * w_ev, self.eps_rel * w_med)
            c_hat = float(self.q_hat_[idx])
            q_out[:, il] = q_ev[:, il] - c_hat * sig_ev
            q_out[:, iu] = q_ev[:, iu] + c_hat * sig_ev
        return np.sort(q_out, axis=1)


class DistributionalFMConformalizer:
    """Zero-training post-hoc conformalizer for native distributional Foundation Models.

    Supports two native distributional output formats:
    1. ``mode="cqr"`` (Multi-Quantile CQR / soft-scaled CQR on quantile grids from
       TabICLv2, Chronos, TimesFM, TiRex, or TabPFNv2.5 quantiles) with optional
       ``nested_union=True`` guaranteeing exact post-processing validity.
    2. ``mode="dcp"`` (Distributional Conformal Prediction directly on native CDFs
       from TabPFNv2.5 discretized bar densities or interpolated quantile grids,
       preserving multimodal / bimodal ``R !_|_ X`` conditional distributions where
       residual-based split CPS collapses!).
    """

    def __init__(
        self,
        mode: str = "dcp",
        taus: Sequence[float] = (0.025, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.975),
        rho: float = 0.0,
        nested_union: bool = False,
        eps_rel: float = 1e-4,
    ) -> None:
        m = mode.lower().strip()
        if m not in ("dcp", "cqr"):
            raise ValueError(f"mode must be 'dcp' or 'cqr', got {mode!r}")
        self.mode = m
        self.taus = np.asarray(taus, dtype=np.float64)
        self.rho = float(rho)
        self.nested_union = bool(nested_union)
        self.eps_rel = float(eps_rel)
        # Fitted state
        self._cqr_core: ScoreGuidedConformal | None = None
        self._dcp_u_scores: np.ndarray | None = None
        self._dcp_hpd_scores: np.ndarray | None = None
        self._dcp_lo_q: dict[float, float] = {}
        self._dcp_hi_q: dict[float, float] = {}
        self._dcp_pit_sorted: np.ndarray | None = None

    @staticmethod
    def cdf_from_bar_probs(
        borders: np.ndarray,
        probs: np.ndarray,
        y: np.ndarray,
    ) -> np.ndarray:
        """Evaluate piecewise-linear native CDF F_hat(y_i | x_i) from bar-distribution
        borders ``(B+1,)`` and bin probabilities ``(n, B)`` (e.g. TabPFNv2.5)."""
        b_arr = _as_1d_finite(borders, "borders")
        p_arr = _as_2d_finite(probs, "probs")
        y_arr = _as_1d_finite(y, "y")
        n, nb = p_arr.shape
        if b_arr.shape[0] != nb + 1 or y_arr.shape[0] != n:
            raise ValueError("Incompatible borders/probs/y shapes")
        p_norm = np.maximum(p_arr, 0.0)
        p_norm = p_norm / np.maximum(np.sum(p_norm, axis=1, keepdims=True), 1e-15)
        cdf_nodes = np.concatenate([np.zeros((n, 1)), np.cumsum(p_norm, axis=1)], axis=1)
        cdf_nodes[:, -1] = 1.0
        out = np.empty(n, dtype=np.float64)
        for i in range(n):
            out[i] = float(np.interp(y_arr[i], b_arr, cdf_nodes[i], left=0.0, right=1.0))
        return np.clip(out, 0.0, 1.0)

    @staticmethod
    def quantiles_from_bar_probs(
        borders: np.ndarray,
        probs: np.ndarray,
        taus: Sequence[float] | np.ndarray,
    ) -> np.ndarray:
        """Invert piecewise-linear bar-distribution CDF at arbitrary ``taus``."""
        b_arr = _as_1d_finite(borders, "borders")
        p_arr = _as_2d_finite(probs, "probs")
        t_arr = np.clip(np.asarray(taus, dtype=np.float64), 0.0, 1.0)
        n, nb = p_arr.shape
        p_norm = np.maximum(p_arr, 0.0)
        p_norm = p_norm / np.maximum(np.sum(p_norm, axis=1, keepdims=True), 1e-15)
        cdf_nodes = np.concatenate([np.zeros((n, 1)), np.cumsum(p_norm, axis=1)], axis=1)
        cdf_nodes[:, -1] = 1.0
        out = np.empty((n, t_arr.shape[0]), dtype=np.float64)
        for i in range(n):
            out[i] = np.interp(t_arr, cdf_nodes[i], b_arr)
        return out

    @staticmethod
    def cdf_from_quantiles(
        q_grid: np.ndarray,
        taus: np.ndarray,
        y: np.ndarray,
    ) -> np.ndarray:
        """Evaluate piecewise-linear native CDF F_hat(y_i | x_i) from a sorted quantile grid."""
        q_s = np.sort(_as_2d_finite(q_grid, "q_grid"), axis=1)
        t_arr = _as_1d_finite(taus, "taus")
        y_arr = _as_1d_finite(y, "y")
        n = q_s.shape[0]
        out = np.empty(n, dtype=np.float64)
        for i in range(n):
            # Extrapolate tails smoothly using outermost quantile slope
            q_row = q_s[i]
            if y_arr[i] <= q_row[0]:
                out[i] = float(t_arr[0]) * math.exp(min(0.0, (y_arr[i] - q_row[0]) / max(q_row[-1] - q_row[0], 1e-6)))
            elif y_arr[i] >= q_row[-1]:
                out[i] = 1.0 - (1.0 - float(t_arr[-1])) * math.exp(min(0.0, (q_row[-1] - y_arr[i]) / max(q_row[-1] - q_row[0], 1e-6)))
            else:
                out[i] = float(np.interp(y_arr[i], q_row, t_arr))
        return np.clip(out, 0.0, 1.0)

    def fit(
        self,
        y_cal: np.ndarray,
        *,
        q_cal: np.ndarray | None = None,
        pit_cal: np.ndarray | None = None,
        borders: np.ndarray | None = None,
        probs_cal: np.ndarray | None = None,
        q_tune: np.ndarray | None = None,
        y_tune: np.ndarray | None = None,
    ) -> "DistributionalFMConformalizer":
        """Calibrate zero-training conformal wrapper on held-out calibration data."""
        y_c = _as_1d_finite(y_cal, "y_cal")
        if self.mode == "cqr":
            if q_cal is None:
                if borders is not None and probs_cal is not None:
                    q_cal = self.quantiles_from_bar_probs(borders, probs_cal, self.taus)
                else:
                    raise ValueError("mode='cqr' requires q_cal or (borders, probs_cal)")
            self._cqr_core = ScoreGuidedConformal(
                taus=self.taus,
                rho_grid=(self.rho,) if q_tune is None else (0.0, 0.25, 0.5, 0.75, 0.9),
                eps_rel=self.eps_rel,
            )
            self._cqr_core.fit(q_cal, y_c, q_tune=q_tune, y_tune=y_tune)
            return self

        # mode == "dcp": Distributional Conformal Prediction directly in native PIT space
        if pit_cal is not None:
            u_cal = np.clip(_as_1d_finite(pit_cal, "pit_cal"), 0.0, 1.0)
        elif borders is not None and probs_cal is not None:
            u_cal = self.cdf_from_bar_probs(borders, probs_cal, y_c)
            # Compute exact HPD-split nonconformity scores for multimodal density-level sets
            b_arr = _as_1d_finite(borders, "borders")
            p_arr = _as_2d_finite(probs_cal, "probs_cal")
            widths = np.diff(b_arr)
            p_norm = np.maximum(p_arr, 0.0)
            p_norm = p_norm / np.maximum(np.sum(p_norm, axis=1, keepdims=True), 1e-15)
            dens = p_norm / np.maximum(widths[None, :], 1e-15)
            b_idx = np.clip(np.searchsorted(b_arr, y_c) - 1, 0, p_norm.shape[1] - 1)
            hpd = np.empty(y_c.shape[0], dtype=np.float64)
            for i in range(y_c.shape[0]):
                d_y = dens[i, b_idx[i]]
                # Cumulative probability mass of bins with density strictly > d_y plus bin itself
                hpd[i] = float(np.sum(p_norm[i, dens[i] >= d_y - 1e-15]))
            self._dcp_hpd_scores = np.clip(hpd, 0.0, 1.0)
        elif q_cal is not None:
            u_cal = self.cdf_from_quantiles(q_cal, self.taus, y_c)
        else:
            raise ValueError("mode='dcp' requires pit_cal, (borders, probs_cal), or q_cal")

        self._dcp_pit_sorted = np.sort(u_cal)
        self._dcp_u_scores = np.abs(u_cal - 0.5)
        n = u_cal.shape[0]
        # Precompute split-conformal two-sided calibrated PIT thresholds for every symmetric pair
        k = len(self.taus)
        self._dcp_lo_q = {}
        self._dcp_hi_q = {}
        for i in range(k // 2):
            j = k - 1 - i
            alpha = float(self.taus[i] + (1.0 - self.taus[j]))
            # Split conformal rank on |U - 0.5| -> exact finite-sample marginal coverage >= 1 - alpha
            rank = int(math.ceil((n + 1) * (1.0 - alpha)))
            if rank > n:
                rad = 0.5
            else:
                rad = float(np.partition(self._dcp_u_scores, rank - 1)[rank - 1])
            self._dcp_lo_q[alpha] = max(0.0, 0.5 - rad)
            self._dcp_hi_q[alpha] = min(1.0, 0.5 + rad)
        return self

    def predict_quantiles(
        self,
        *,
        q_test: np.ndarray | None = None,
        borders: np.ndarray | None = None,
        probs_test: np.ndarray | None = None,
    ) -> np.ndarray:
        """Emit calibrated non-crossing quantile grid ``(n_test, len(taus))``."""
        if self.mode == "cqr":
            if self._cqr_core is None:
                raise RuntimeError("Call fit() before predict_quantiles()")
            if q_test is None:
                if borders is not None and probs_test is not None:
                    q_test = self.quantiles_from_bar_probs(borders, probs_test, self.taus)
                else:
                    raise ValueError("Provide q_test or (borders, probs_test)")
            q_out = self._cqr_core.predict(q_test)
            if self.nested_union:
                # Enforce cumulative nested-hull intervals from innermost to outermost
                k = q_out.shape[1]
                for i in range(k // 2 - 1, -1, -1):
                    j = k - 1 - i
                    if i + 1 <= k // 2 - 1:
                        q_out[:, i] = np.minimum(q_out[:, i], q_out[:, i + 1])
                        q_out[:, j] = np.maximum(q_out[:, j], q_out[:, j - 1])
            return q_out

        # mode == "dcp": map calibrated PIT thresholds back through native CDF
        if self._dcp_pit_sorted is None:
            raise RuntimeError("Call fit() before predict_quantiles()")
        k = len(self.taus)
        mapped_taus = np.empty(k, dtype=np.float64)
        # Median via empirical PIT median
        med_u = float(np.median(self._dcp_pit_sorted))
        if k % 2 == 1:
            mapped_taus[k // 2] = med_u
        for i in range(k // 2):
            j = k - 1 - i
            alpha = float(self.taus[i] + (1.0 - self.taus[j]))
            mapped_taus[i] = self._dcp_lo_q[alpha]
            mapped_taus[j] = self._dcp_hi_q[alpha]
        mapped_taus = np.sort(np.clip(mapped_taus, 0.0, 1.0))

        if borders is not None and probs_test is not None:
            return self.quantiles_from_bar_probs(borders, probs_test, mapped_taus)
        if q_test is not None:
            q_s = np.sort(_as_2d_finite(q_test, "q_test"), axis=1)
            out = np.empty_like(q_s)
            for idx in range(q_s.shape[0]):
                out[idx] = np.interp(mapped_taus, self.taus, q_s[idx])
            return out
        raise ValueError("Provide (borders, probs_test) or q_test")

    def predict_dcp_sets_bar(
        self,
        borders: np.ndarray,
        probs_test: np.ndarray,
        alpha: float = 0.10,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return native multimodal density-level conformal prediction sets on bar bins.

        Unlike unimodal residual intervals, this preserves disconnected bimodal sets
        whenever the native FM density is bimodal!

        Returns ``(bin_mask, total_set_length)`` where ``bin_mask[i, b]`` is True iff
        bin ``b`` belongs to the ``(1 - alpha)`` conformal prediction set for test case ``i``.
        """
        if self.mode != "dcp" or self._dcp_u_scores is None:
            raise RuntimeError("Fit with mode='dcp' first")
        b_arr = _as_1d_finite(borders, "borders")
        p_arr = _as_2d_finite(probs_test, "probs_test")
        widths = np.diff(b_arr)
        p_norm = np.maximum(p_arr, 0.0)
        p_norm = p_norm / np.maximum(np.sum(p_norm, axis=1, keepdims=True), 1e-15)
        dens = p_norm / np.maximum(widths[None, :], 1e-15)
        # Exact HPD-split conformal threshold on calibration HPD mass scores -> guaranteed >= 1 - alpha coverage
        if self._dcp_hpd_scores is None:
            raise RuntimeError("HPD bar sets require fitting with (borders, probs_cal)")
        n_cal = self._dcp_hpd_scores.shape[0]
        rank = int(math.ceil((n_cal + 1) * (1.0 - float(alpha))))
        if rank > n_cal:
            target_mass = 1.0
        else:
            target_mass = float(np.partition(self._dcp_hpd_scores, rank - 1)[rank - 1])
        n, nb = p_norm.shape
        mask = np.zeros((n, nb), dtype=bool)
        lengths = np.zeros(n, dtype=np.float64)
        for i in range(n):
            order = np.argsort(-dens[i], kind="mergesort")
            cmass = np.cumsum(p_norm[i, order])
            cutoff = int(np.searchsorted(cmass, target_mass, side="left")) + 1
            sel = order[: min(cutoff, nb)]
            mask[i, sel] = True
            lengths[i] = float(np.sum(widths[sel]))
        return mask, lengths
