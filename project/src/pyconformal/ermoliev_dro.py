"""Ermoliev--Gaivoronski (1984) measure-space duality for distributionally robust
expectation and moment-constrained conformal sensitivity analysis.

Implements:

* :class:`ErmolievMeasureDRO`: pure-NumPy exact bounded-variable two-phase
  revised simplex solver for worst-case expectation over pointwise likelihood-ratio
  density bands combined with observable target moment boxes, with minimum-L1
  slack repair when empirical moment boxes are infeasible.
* :class:`ErmolievConformalSensitivity`: moment-constrained sensitivity
  conformal predictor (MSM density bands + Bonferroni Theorem 1 PAC target
  moment box + conservative test-point weight ``w_{n+1} = gamma / (n + gamma)``).

Primary source:
  Yu. M. Ermoliev & A. A. Gaivoronski (1984), "Stochastic Quasigradient Methods
  and Their Implementation", IIASA Working Paper WP-84-55 / Kiev Glushkov Institute.

Copyright © 2026 Valery Manokhin.
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
import math
from typing import Optional

import numpy as np

from pyconformal._quantile import _check_alpha

__all__ = [
    "ErmolievSensitivityResult",
    "ErmolievMeasureDRO",
    "ErmolievConformalSensitivity",
]


@dataclass
class ErmolievSensitivityResult:
    """Result container for Ermoliev--Gaivoronski (1984) conformal sensitivity quantile."""

    quantile: float
    weights: np.ndarray
    slack_l1: float
    repaired: bool
    status: str


def _solve_bounded_knapsack_max(
    losses: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    tol: float = 1e-12,
) -> tuple[float, np.ndarray]:
    """Exact O(n log n) maximization of ``w @ losses`` s.t. ``sum(w) == 1, lo <= w <= hi``."""
    sum_lo = float(np.sum(lo))
    sum_hi = float(np.sum(hi))
    if sum_lo > 1.0 + tol or sum_hi < 1.0 - tol:
        raise RuntimeError(
            f"Probability bounds are infeasible: sum(lo)={sum_lo:.6g}, sum(hi)={sum_hi:.6g}."
        )
    w = lo.copy()
    rem = max(0.0, 1.0 - sum_lo)
    if rem > 0.0:
        order = np.argsort(-losses, kind="mergesort")
        cap = np.maximum(hi[order] - lo[order], 0.0)
        cum = np.cumsum(cap)
        full_mask = cum <= rem
        if np.any(full_mask):
            last_full = int(np.nonzero(full_mask)[0][-1])
            w[order[: last_full + 1]] = hi[order[: last_full + 1]]
            leftover = rem - float(cum[last_full])
            next_idx = last_full + 1
        else:
            leftover = rem
            next_idx = 0
        if leftover > 0.0 and next_idx < len(order):
            j = order[next_idx]
            w[j] = min(hi[j], lo[j] + leftover)
    w = np.clip(w, lo, hi)
    s = float(np.sum(w))
    if abs(s - 1.0) > 1e-12 and s > 0.0:
        w = w / s
    return float(w @ losses), w


def _simplex_solve(
    A: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    u: np.ndarray,
    basis: np.ndarray,
    state: np.ndarray,
    x_B: np.ndarray,
    *,
    tol: float = 1e-9,
    piv_tol: float = 1e-10,
    max_iter: int = 5000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Bounded-variable revised simplex maximizing ``c @ x`` s.t. ``A @ x == b, 0 <= x <= u``.

    ``state[j]`` is ``0`` (basic), ``-1`` (nonbasic at lower bound 0), or
    ``+1`` (nonbasic at upper bound ``u[j]``). Variables with ``u[j] == 0``
    are treated as fixed at 0 and never enter the basis.
    """
    m, n = A.shape
    basis = basis.copy()
    state = state.copy()
    x_B = x_B.copy()
    ub_finite = np.isfinite(u)

    def _refactor() -> np.ndarray:
        rhs = b.copy()
        at_ub = state == 1
        if np.any(at_ub):
            rhs -= A[:, at_ub] @ u[at_ub]
        B_mat = A[:, basis]
        try:
            return np.linalg.solve(B_mat, rhs)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(B_mat, rhs, rcond=None)[0]

    def _obj() -> float:
        val = float(c[basis] @ x_B)
        at_ub = state == 1
        if np.any(at_ub):
            val += float(c[at_ub] @ u[at_ub])
        return val

    x_B = _refactor()
    prev_obj = _obj()
    stall = 0
    use_bland = False
    refactor_every = 40
    optimal = False

    for it in range(max_iter):
        if it > 0 and it % refactor_every == 0:
            x_B = _refactor()

        B = A[:, basis]
        c_B = c[basis]
        try:
            pi = np.linalg.solve(B.T, c_B)
        except np.linalg.LinAlgError:
            pi = np.linalg.lstsq(B.T, c_B, rcond=None)[0]

        rc = c - pi @ A

        # Eligible entering variables (excluding fixed variables with u[j] == 0)
        can_inc = (state == -1) & (u > 0.0) & (rc > tol)
        can_dec = (state == 1) & ub_finite & (u > 0.0) & (rc < -tol)
        cand_mask = can_inc | can_dec

        if not np.any(cand_mask):
            # Refactorize once to guard against stale basis drift before declaring optimal
            x_B = _refactor()
            B = A[:, basis]
            try:
                pi = np.linalg.solve(B.T, c_B)
            except np.linalg.LinAlgError:
                pi = np.linalg.lstsq(B.T, c_B, rcond=None)[0]
            rc = c - pi @ A
            can_inc = (state == -1) & (u > 0.0) & (rc > tol)
            can_dec = (state == 1) & ub_finite & (u > 0.0) & (rc < -tol)
            cand_mask = can_inc | can_dec
            if not np.any(cand_mask):
                optimal = True
                break

        cand_idx = np.flatnonzero(cand_mask)
        if use_bland:
            enter = int(cand_idx[0])
        else:
            enter = int(cand_idx[int(np.argmax(np.abs(rc[cand_idx])))])
        direction = 1.0 if state[enter] == -1 else -1.0

        try:
            d = np.linalg.solve(B, A[:, enter])
        except np.linalg.LinAlgError:
            d = np.linalg.lstsq(B, A[:, enter], rcond=None)[0]
        delta = direction * d

        # Ratio test: entering variable's own bound flip
        theta = float(u[enter])
        leave_pos = -1
        leave_bound = 1 if direction > 0.0 else -1

        for i in range(m):
            di = float(delta[i])
            bi = int(basis[i])
            if di > piv_tol:
                num = float(x_B[i])
                if num < 0.0:
                    num = 0.0
                ratio = num / di
                if ratio < theta - 1e-12:
                    theta = ratio
                    leave_pos = i
                    leave_bound = -1
                elif abs(ratio - theta) <= 1e-12:
                    if leave_pos == -1:
                        leave_pos = i
                        leave_bound = -1
                    elif use_bland and bi < int(basis[leave_pos]):
                        leave_pos = i
                        leave_bound = -1
                    elif not use_bland and abs(di) > abs(delta[leave_pos]):
                        leave_pos = i
                        leave_bound = -1
            elif di < -piv_tol and ub_finite[bi]:
                num = float(u[bi] - x_B[i])
                if num < 0.0:
                    num = 0.0
                ratio = num / (-di)
                if ratio < theta - 1e-12:
                    theta = ratio
                    leave_pos = i
                    leave_bound = 1
                elif abs(ratio - theta) <= 1e-12:
                    if leave_pos == -1:
                        leave_pos = i
                        leave_bound = 1
                    elif use_bland and bi < int(basis[leave_pos]):
                        leave_pos = i
                        leave_bound = 1
                    elif not use_bland and abs(di) > abs(delta[leave_pos]):
                        leave_pos = i
                        leave_bound = 1

        if not math.isfinite(theta):
            raise RuntimeError("ErmolievMeasureDRO LP appears unbounded.")

        if leave_pos == -1:
            # Bound flip of entering variable
            x_B = x_B - theta * delta
            state[enter] = 1 if direction > 0.0 else -1
        else:
            old_b = int(basis[leave_pos])
            x_B = x_B - theta * delta
            x_B[leave_pos] = theta if direction > 0.0 else (float(u[enter]) - theta)
            basis[leave_pos] = enter
            state[enter] = 0
            state[old_b] = leave_bound

        cur_obj = _obj()
        if cur_obj - prev_obj <= 1e-12 * max(1.0, abs(prev_obj)):
            stall += 1
            if stall >= 12:
                use_bland = True
        else:
            stall = 0
            if use_bland and stall == 0:
                use_bland = False
        prev_obj = cur_obj

    x_B = _refactor()
    return basis, state, x_B, optimal


def _solve_measure_dro_lp(
    losses: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    A_ub: Optional[np.ndarray],
    b_ub: Optional[np.ndarray],
    allow_slack_repair: bool,
) -> tuple[float, np.ndarray, float]:
    """Pure-NumPy exact solver for Ermoliev--Gaivoronski primal measure-space LP."""
    n = losses.shape[0]
    if A_ub is None or b_ub is None or A_ub.shape[0] == 0:
        val, w = _solve_bounded_knapsack_max(losses, lo, hi)
        return val, w, 0.0

    m = A_ub.shape[0]
    sum_lo = float(np.sum(lo))
    sum_hi = float(np.sum(hi))
    if sum_lo > 1.0 + 1e-10 or sum_hi < 1.0 - 1e-10:
        raise RuntimeError(
            f"Probability bounds are infeasible: sum(lo)={sum_lo:.6g}, sum(hi)={sum_hi:.6g}."
        )

    # Shift to x = w - lo with 0 <= x <= u_bar
    u_bar = np.maximum(hi - lo, 0.0)
    b0 = max(0.0, 1.0 - sum_lo)
    free_idx = np.flatnonzero(u_bar > 1e-15)
    n_x = free_idx.size

    base_val = float(lo @ losses)
    if n_x == 0:
        w = lo.copy()
        s = float(np.sum(w))
        if abs(s - 1.0) > 1e-9:
            raise RuntimeError("Degenerate zero-width probability bounds do not sum to 1.")
        viol = np.maximum(A_ub @ w - b_ub, 0.0)
        sl = float(np.sum(viol))
        if sl > 1e-9 and not allow_slack_repair:
            raise RuntimeError(f"ErmolievMeasureDRO LP infeasible without repair (slack={sl:.6g}).")
        return base_val, w, 0.0 if sl <= 1e-9 else sl

    u_x = u_bar[free_idx]
    c_x = losses[free_idx]
    b_tilde = b_ub - A_ub @ lo
    A_x = A_ub[:, free_idx]

    # Row scaling for numerical conditioning while keeping exact L1 slack in original units
    row_scale = np.maximum(np.max(np.abs(A_x), axis=1), np.abs(b_tilde))
    row_scale = np.maximum(row_scale, 1.0)
    A_hat = A_x / row_scale[:, None]
    b_hat = b_tilde / row_scale

    # Columns: [0..n_x-1] = x, [n_x..n_x+m-1] = slack s >= 0, [n_x+m..n_x+2m-1] = violation v >= 0
    M = 1 + m
    N = n_x + 2 * m
    A = np.zeros((M, N), dtype=float)
    A[0, :n_x] = 1.0
    A[1:, :n_x] = A_hat
    A[1:, n_x : n_x + m] = np.eye(m, dtype=float)
    A[1:, n_x + m :] = -np.eye(m, dtype=float)

    b = np.empty(M, dtype=float)
    b[0] = b0
    b[1:] = b_hat

    u = np.full(N, math.inf, dtype=float)
    u[:n_x] = u_x

    # Greedy feasible initialization for equality row 0: sum(x) == b0
    state = np.full(N, -1, dtype=np.int8)
    x_init = np.zeros(n_x, dtype=float)
    rem = b0
    basic_x = -1
    for j in range(n_x):
        if rem <= u_x[j] + 1e-15:
            x_init[j] = max(0.0, min(u_x[j], rem))
            basic_x = j
            state[j] = 0
            rem = 0.0
            break
        x_init[j] = u_x[j]
        state[j] = 1
        rem -= u_x[j]
    if basic_x == -1:
        basic_x = n_x - 1
        state[basic_x] = 0

    rho = b_hat - A_hat @ x_init
    basis = np.empty(M, dtype=int)
    x_B = np.empty(M, dtype=float)
    basis[0] = basic_x
    x_B[0] = x_init[basic_x]
    for r in range(m):
        if rho[r] >= 0.0:
            col = n_x + r
            basis[1 + r] = col
            state[col] = 0
            x_B[1 + r] = rho[r]
        else:
            col = n_x + m + r
            basis[1 + r] = col
            state[col] = 0
            x_B[1 + r] = -rho[r]

    # Phase I: minimize sum_r (row_scale[r] * v_r) = exact minimum-L1 slack repair
    c_p1 = np.zeros(N, dtype=float)
    c_p1[n_x + m :] = -row_scale
    max_iter = max(3000, 25 * (M + n_x))
    basis, state, x_B, ok1 = _simplex_solve(A, b, c_p1, u, basis, state, x_B, max_iter=max_iter)
    if not ok1:
        raise RuntimeError("ErmolievMeasureDRO Phase I simplex did not converge.")

    # Extract violation values in original units
    v_vals = np.zeros(m, dtype=float)
    for pos in range(M):
        col = int(basis[pos])
        if col >= n_x + m:
            v_vals[col - (n_x + m)] = max(0.0, float(x_B[pos]))
    s_opt = v_vals * row_scale
    total_slack = float(np.sum(s_opt))

    repaired = total_slack > 1e-8
    if repaired and not allow_slack_repair:
        raise RuntimeError(
            f"ErmolievMeasureDRO LP infeasible without repair (min L1 slack={total_slack:.6g})."
        )

    # Transition to Phase II: fix all violation vars v_r to 0 (upper bound 0)
    b_p2 = b.copy()
    if repaired:
        eps_scaled = 1e-7 / row_scale
        b_p2[1:] = b_hat + v_vals + eps_scaled
    else:
        eps_scaled = np.zeros(m, dtype=float)

    u_p2 = u.copy()
    u_p2[n_x + m :] = 0.0
    for pos in range(M):
        col = int(basis[pos])
        if col >= n_x + m:
            r = col - (n_x + m)
            slack_col = n_x + r
            # Replace v_r (col -e_r) with slack s_r (col +e_r); basis stays nonsingular
            basis[pos] = slack_col
            state[col] = -1
            state[slack_col] = 0
            x_B[pos] = float(eps_scaled[r]) if repaired else 0.0

    # Handle any v_r left nonbasic at UB (impossible in Phase I, defensive)
    state[n_x + m :] = -1

    c_p2 = np.zeros(N, dtype=float)
    c_p2[:n_x] = c_x
    basis, state, x_B, ok2 = _simplex_solve(A, b_p2, c_p2, u_p2, basis, state, x_B, max_iter=max_iter)
    if not ok2:
        raise RuntimeError("ErmolievMeasureDRO Phase II simplex did not converge.")

    x_sol = np.zeros(n_x, dtype=float)
    at_ub_x = state[:n_x] == 1
    x_sol[at_ub_x] = u_x[at_ub_x]
    for pos in range(M):
        col = int(basis[pos])
        if col < n_x:
            x_sol[col] = float(x_B[pos])

    w = lo.copy()
    w[free_idx] = lo[free_idx] + x_sol
    w = np.clip(w, lo, hi)
    s_sum = float(np.sum(w))
    if s_sum <= 0.0 or not math.isfinite(s_sum):
        raise RuntimeError("ErmolievMeasureDRO returned invalid probability vector.")
    if abs(s_sum - 1.0) > 1e-12:
        w = w / s_sum

    # Check primal residual of equality and (repaired) inequalities
    if abs(float(np.sum(w)) - 1.0) > 1e-6:
        raise RuntimeError("ErmolievMeasureDRO failed normalization check.")
    b_check = (b_ub + s_opt + 1e-7) if repaired else b_ub
    max_viol = float(np.max(A_ub @ w - b_check)) if m > 0 else 0.0
    if max_viol > 1e-5 * float(np.max(row_scale)):
        raise RuntimeError(f"ErmolievMeasureDRO residual check failed (max_viol={max_viol:.3e}).")

    reported_slack = total_slack if repaired else 0.0
    return float(w @ losses), w, reported_slack


class ErmolievMeasureDRO:
    """Distributionally robust expectation via Ermoliev--Gaivoronski (1984)
    measure-space duality under combined pointwise likelihood-ratio bands and
    observable target moment boxes:

    .. math::

        \\max_w \\sum_{i=1}^n w_i \\ell_i \\quad \\text{s.t.} \\quad
        \\sum_{i=1}^n w_i = 1, \\quad
        l_i \\le w_i \\le u_i, \\quad
        m_{\\mathrm{lo}} \\le M^\\top w \\le m_{\\mathrm{hi}}.

    Solved exactly in pure NumPy via bounded-variable two-phase revised simplex
    (and exact ``O(n log n)`` bounded knapsack when no moment constraints are
    supplied). Falls back to minimum-L1 slack repair when empirical moment boxes
    are infeasible and ``allow_slack_repair=True``.

    Parameters
    ----------
    gamma : float, default=1.5
        Marginal Sensitivity Model likelihood-ratio bound (``gamma >= 1.0``).
    allow_slack_repair : bool, default=True
        If ``True``, apply minimum-L1 slack repair when moment boxes are infeasible.

    References
    ----------
    Ermoliev, Yu. M. and Gaivoronski, A. A. (1984). Stochastic quasigradient
    methods and their implementation. IIASA Working Paper WP-84-55.
    """

    def __init__(self, gamma: float = 1.5, allow_slack_repair: bool = True) -> None:
        g = float(gamma)
        if not math.isfinite(g) or g < 1.0:
            raise ValueError("Sensitivity parameter gamma must be finite and satisfy gamma >= 1.0.")
        self.gamma = g
        self.allow_slack_repair = bool(allow_slack_repair)

    def get_params(self, deep: bool = False) -> dict:
        names = [p for p in inspect.signature(type(self).__init__).parameters if p != "self"]
        return {n: getattr(self, n) for n in names}

    def set_params(self, **params) -> "ErmolievMeasureDRO":
        valid = self.get_params()
        for k in params:
            if k not in valid:
                raise ValueError(f"Unknown parameter {k!r} for {type(self).__name__}.")
        fresh = type(self)(**{**valid, **params})
        self.__dict__.clear()
        self.__dict__.update(fresh.__dict__)
        return self

    def _default_bounds(self, n: int, base_weights: Optional[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        if base_weights is None:
            p0 = np.full(n, 1.0 / n, dtype=float)
        else:
            p0 = np.asarray(base_weights, dtype=float).ravel()
            if p0.shape[0] != n:
                raise ValueError(f"base_weights length {p0.shape[0]} does not match losses length {n}.")
            if not np.all(np.isfinite(p0)) or np.any(p0 < 0.0):
                raise ValueError("base_weights must be finite and non-negative.")
            s = float(np.sum(p0))
            if s <= 0.0:
                raise ValueError("base_weights must have positive sum.")
            p0 = p0 / s
        lo = p0 / self.gamma
        hi = np.minimum(1.0, p0 * self.gamma)
        return lo, hi

    def worst_case_expectation(
        self,
        losses: np.ndarray,
        moments: Optional[np.ndarray] = None,
        moment_lo: Optional[np.ndarray] = None,
        moment_hi: Optional[np.ndarray] = None,
        base_weights: Optional[np.ndarray] = None,
    ) -> tuple[float, np.ndarray, float]:
        """Solve exact primal LP and return ``(worst_case_value, optimal_weights, l1_slack)``."""
        z = np.asarray(losses, dtype=float).ravel()
        n = len(z)
        if n == 0:
            raise ValueError("losses must be non-empty.")
        if not np.all(np.isfinite(z)):
            raise ValueError("losses must contain only finite values.")

        lo, hi = self._default_bounds(n, base_weights)

        A_ub_list = []
        b_ub_list = []
        if moments is not None:
            M = np.asarray(moments, dtype=float)
            if M.ndim == 1:
                M = M[:, None]
            if M.ndim != 2 or M.shape[0] != n or M.shape[1] == 0:
                raise ValueError(f"moments shape {M.shape} incompatible with losses length {n}.")
            if not np.all(np.isfinite(M)):
                raise ValueError("moments must contain only finite values.")
            k_mom = M.shape[1]
            m_lo_arr = None
            m_hi_arr = None
            if moment_hi is not None:
                m_hi_arr = np.asarray(moment_hi, dtype=float).ravel()
                if m_hi_arr.shape[0] != k_mom or not np.all(np.isfinite(m_hi_arr)):
                    raise ValueError(f"moment_hi must be finite with length {k_mom}.")
                A_ub_list.append(M.T)
                b_ub_list.append(m_hi_arr)
            if moment_lo is not None:
                m_lo_arr = np.asarray(moment_lo, dtype=float).ravel()
                if m_lo_arr.shape[0] != k_mom or not np.all(np.isfinite(m_lo_arr)):
                    raise ValueError(f"moment_lo must be finite with length {k_mom}.")
                A_ub_list.append(-M.T)
                b_ub_list.append(-m_lo_arr)
            if m_lo_arr is not None and m_hi_arr is not None and np.any(m_lo_arr > m_hi_arr):
                raise ValueError("moment_lo must be <= moment_hi elementwise.")
        elif moment_lo is not None or moment_hi is not None:
            raise ValueError("Pass moments= when supplying moment_lo= or moment_hi=.")

        A_ub = np.vstack(A_ub_list) if A_ub_list else None
        b_ub = np.concatenate(b_ub_list) if b_ub_list else None
        return _solve_measure_dro_lp(z, lo, hi, A_ub, b_ub, self.allow_slack_repair)


class ErmolievConformalSensitivity:
    """Moment-constrained sensitivity conformal predictor
    (Ermoliev--Gaivoronski 1984 + Theorem 1 Bonferroni PAC target moment box).

    Computes the smallest threshold ``q`` such that the worst-case shifted
    miscoverage probability (including the conservative test-point weight
    ``w_{n+1} = gamma / (n + gamma)``) does not exceed ``alpha``:

    .. math::

        \\sup_{w \\in \\mathcal{U}(\\Gamma, B_\\delta)}
        \\left( (1 - \\bar{w}_{n+1}) \\sum_{i=1}^n w_i \\mathbf{1}\\{S_i > q\\}
        + \\bar{w}_{n+1} \\right) \\le \\alpha.

    Parameters
    ----------
    gamma : float, default=1.5
        Marginal Sensitivity Model likelihood-ratio bound (``gamma >= 1.0``).
    alpha : float, default=0.10
        Target miscoverage level strictly in ``(0, 1)``.
    delta_moment : float, default=0.02
        Bonferroni failure budget for Gaussian target-moment confidence boxes
        when ``target_moment_se`` is provided (strictly in ``(0, 1)``).
    """

    def __init__(
        self,
        gamma: float = 1.5,
        alpha: float = 0.10,
        delta_moment: float = 0.02,
    ) -> None:
        g = float(gamma)
        if not math.isfinite(g) or g < 1.0:
            raise ValueError("Sensitivity parameter gamma must be finite and satisfy gamma >= 1.0.")
        dm = float(delta_moment)
        if not math.isfinite(dm) or not (0.0 < dm < 1.0):
            raise ValueError("delta_moment must lie strictly in (0, 1).")
        self.gamma = g
        self.alpha = _check_alpha(alpha)
        self.delta_moment = dm
        self._dro = ErmolievMeasureDRO(gamma=self.gamma, allow_slack_repair=True)
        self.result_: Optional[ErmolievSensitivityResult] = None

    def get_params(self, deep: bool = False) -> dict:
        names = [p for p in inspect.signature(type(self).__init__).parameters if p != "self"]
        return {n: getattr(self, n) for n in names}

    def set_params(self, **params) -> "ErmolievConformalSensitivity":
        valid = self.get_params()
        for k in params:
            if k not in valid:
                raise ValueError(f"Unknown parameter {k!r} for {type(self).__name__}.")
        fresh = type(self)(**{**valid, **params})
        self.__dict__.clear()
        self.__dict__.update(fresh.__dict__)
        return self

    def fit_calibration(
        self,
        cal_scores: np.ndarray,
        cal_moments: Optional[np.ndarray] = None,
        target_moments: Optional[np.ndarray] = None,
        target_moment_se: Optional[np.ndarray] = None,
    ) -> "ErmolievConformalSensitivity":
        """Calibrate worst-case sensitivity threshold on held-out calibration scores."""
        scores = np.asarray(cal_scores, dtype=float).ravel()
        n = len(scores)
        if n < 5:
            raise ValueError("Need at least 5 calibration scores.")
        if not np.all(np.isfinite(scores)):
            raise ValueError("cal_scores must contain only finite values.")

        if (cal_moments is None) != (target_moments is None):
            raise ValueError("Provide both cal_moments and target_moments, or neither.")

        m_lo = m_hi = None
        M = None
        if cal_moments is not None and target_moments is not None:
            M = np.asarray(cal_moments, dtype=float)
            if M.ndim == 1:
                M = M[:, None]
            if M.ndim != 2 or M.shape[0] != n or M.shape[1] == 0:
                raise ValueError(f"cal_moments shape {M.shape} incompatible with cal_scores length {n}.")
            if not np.all(np.isfinite(M)):
                raise ValueError("cal_moments must contain only finite values.")
            t_mean = np.asarray(target_moments, dtype=float).ravel()
            k_mom = M.shape[1]
            if t_mean.shape[0] != k_mom or not np.all(np.isfinite(t_mean)):
                raise ValueError(f"target_moments must be finite with length {k_mom}.")
            if target_moment_se is not None:
                se = np.asarray(target_moment_se, dtype=float).ravel()
                if se.shape[0] != k_mom or not np.all(np.isfinite(se)) or np.any(se < 0.0):
                    raise ValueError(f"target_moment_se must be finite and non-negative with length {k_mom}.")
                # Bonferroni Gaussian confidence half-width (Theorem 1 PAC box)
                z_crit = math.sqrt(2.0 * math.log(2.0 * k_mom / max(self.delta_moment, 1e-12)))
                half_w = z_crit * se
            else:
                half_w = np.zeros_like(t_mean)
            m_lo = t_mean - half_w
            m_hi = t_mean + half_w

        # Conservative test-point weight w_{n+1} <= gamma / (n + gamma)
        w_test_max = self.gamma / (n + self.gamma)
        alpha_eff = self.alpha - w_test_max
        if alpha_eff <= 0.0:
            self.result_ = ErmolievSensitivityResult(
                quantile=float("inf"),
                weights=np.full(n, 1.0 / n, dtype=float),
                slack_l1=0.0,
                repaired=False,
                status="infinite_threshold_small_n",
            )
            return self

        uniq = np.sort(np.unique(scores))
        lo_idx, hi_idx = 0, len(uniq) - 1
        best_q = float(uniq[-1])
        best_w = np.full(n, 1.0 / n, dtype=float)
        best_slack = 0.0

        # Binary search over unique sorted calibration scores (monotone worst-case miscoverage)
        while lo_idx <= hi_idx:
            mid = (lo_idx + hi_idx) // 2
            q_cand = float(uniq[mid])
            ind = (scores > q_cand).astype(float)
            wc_miscov, w_opt, sl = self._dro.worst_case_expectation(
                losses=ind, moments=M, moment_lo=m_lo, moment_hi=m_hi
            )
            total_miscov = (1.0 - w_test_max) * wc_miscov + w_test_max
            if total_miscov <= self.alpha + 1e-12:
                best_q = q_cand
                best_w = w_opt
                best_slack = sl
                hi_idx = mid - 1
            else:
                lo_idx = mid + 1

        self.result_ = ErmolievSensitivityResult(
            quantile=best_q,
            weights=best_w,
            slack_l1=best_slack,
            repaired=best_slack > 1e-9,
            status="ok",
        )
        return self

    def predict_intervals(self, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return symmetric sensitivity prediction intervals ``(lower, upper)``."""
        if self.result_ is None:
            raise RuntimeError("Call fit_calibration() before predict_intervals().")
        yp = np.asarray(y_pred, dtype=float)
        if not np.all(np.isfinite(yp)):
            raise ValueError("y_pred must contain only finite values.")
        q = self.result_.quantile
        return yp - q, yp + q
