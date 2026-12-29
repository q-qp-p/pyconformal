"""Venn-Abers calibrated early-exit with Conformal Risk Control and Learn-Then-Test.

Provides :class:`ConformalEarlyExit`, a pure-NumPy estimator for adaptive-depth
models (such as looped transformers) that:

1. Calibrates per-depth confidence scores (or transfers a single shared
   depth calibrator across unseen depths) via Inductive Venn-Abers predictors
   (:class:`~pyconformal.venn_abers.VennAbers`), yielding calibrated pairs
   ``(p0, p1)`` and minimax-merged probabilities ``p_reg``.
2. Selects a stopping threshold ``lambda_hat`` on held-out calibration runs
   to control the excess error relative to an oracle/max depth under either:

   * ``mode="crc"`` (Conformal Risk Control; Angelopoulos et al., ICLR 2024):
     guarantees ``E[excess_error] <= alpha`` in finite samples using a
     monotone upper envelope over stopping thresholds, or
   * ``mode="ltt"`` (Learn-Then-Test; Angelopoulos et al., JACM 2025):
     guarantees ``P(R(lambda_hat) <= alpha) >= 1 - delta`` in finite samples
     using Clopper-Pearson (exact Binomial) or Hoeffding-Bentkus p-values
     with FWER control, closing single-split fluctuations at tight ``alpha``.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

import numpy as np

from pyconformal._quantile import _check_alpha
from pyconformal.risk import _binom_cdf
from pyconformal.venn_abers import _IVAP, _check_merge, _merge

__all__ = ["ConformalEarlyExit"]

_MODES = ("crc", "ltt")
_LTT_BOUNDS = ("clopper_pearson", "binomial", "hb", "hoeffding", "bentkus")
_LTT_CORRECTIONS = ("fixed_sequence", "holm", "bonferroni")
_CRITERIA = ("p0", "p_reg")


def _check_mode(mode: str) -> str:
    if mode not in _MODES:
        raise ValueError(f"mode must be one of {_MODES}, got {mode!r}.")
    return mode


def _check_ltt_bound(bound: str) -> str:
    if bound not in _LTT_BOUNDS:
        raise ValueError(f"ltt_bound must be one of {_LTT_BOUNDS}, got {bound!r}.")
    return bound


def _check_ltt_correction(correction: str) -> str:
    if correction not in _LTT_CORRECTIONS:
        raise ValueError(f"ltt_correction must be one of {_LTT_CORRECTIONS}, got {correction!r}.")
    return correction


def _check_criterion(criterion: str) -> str:
    if criterion not in _CRITERIA:
        raise ValueError(f"criterion must be one of {_CRITERIA}, got {criterion!r}.")
    return criterion


def _as_1d_scores(arr: Any, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 2 and a.shape[1] == 2:
        a = a[:, 1]
    elif a.ndim != 1:
        raise ValueError(f"{name} must be 1-D (or (n, 2) probabilities), got shape {a.shape}.")
    if a.shape[0] == 0:
        raise ValueError(f"{name} must be non-empty.")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must contain only finite values.")
    return a


def _as_1d_binary(arr: Any, name: str, n: int) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {a.shape}.")
    if a.shape[0] != n:
        raise ValueError(f"{name} length {a.shape[0]} does not match scores length {n}.")
    if a.dtype == bool:
        return a.copy()
    if np.issubdtype(a.dtype, np.number):
        if not np.all(np.isfinite(a)) or not np.all((a == 0) | (a == 1)):
            raise ValueError(f"{name} must contain only boolean or 0/1 values.")
        return a.astype(bool)
    raise ValueError(f"{name} must be boolean or 0/1 numeric array.")


def _normalize_depth_inputs(
    scores_by_depth: Any,
    correct_by_depth: Any = None,
    *,
    default_depths: tuple[Any, ...] | None = None,
) -> tuple[tuple[Any, ...], np.ndarray, np.ndarray | None]:
    """Normalize dict or 2-D array inputs into (sorted_depths, scores_2d, correct_2d)."""
    if isinstance(scores_by_depth, Mapping):
        if len(scores_by_depth) == 0:
            raise ValueError("scores_by_depth mapping must be non-empty.")
        try:
            depths = tuple(sorted(scores_by_depth.keys()))
        except TypeError as exc:
            raise ValueError("scores_by_depth keys must be mutually comparable.") from exc
        cols = [_as_1d_scores(scores_by_depth[d], f"scores_by_depth[{d!r}]") for d in depths]
        n = cols[0].shape[0]
        for d, c in zip(depths, cols):
            if c.shape[0] != n:
                raise ValueError(
                    f"Depth {d!r} has {c.shape[0]} samples, expected {n}."
                )
        S = np.column_stack(cols)
        if correct_by_depth is None:
            return depths, S, None
        if not isinstance(correct_by_depth, Mapping):
            raise TypeError("correct_by_depth must be a mapping when scores_by_depth is a mapping.")
        missing = [d for d in depths if d not in correct_by_depth]
        if missing:
            raise ValueError(f"correct_by_depth is missing depth(s): {missing}.")
        ccols = [_as_1d_binary(correct_by_depth[d], f"correct_by_depth[{d!r}]", n) for d in depths]
        C = np.column_stack(ccols)
        return depths, S, C

    S = np.asarray(scores_by_depth, dtype=np.float64)
    if S.ndim != 2 or S.shape[0] == 0 or S.shape[1] == 0:
        raise ValueError("scores_by_depth array must be non-empty 2-D of shape (n_samples, n_depths).")
    if not np.all(np.isfinite(S)):
        raise ValueError("scores_by_depth must contain only finite values.")
    n, k = S.shape
    if default_depths is not None and len(default_depths) == k:
        depths = tuple(default_depths)
    else:
        depths = tuple(range(1, k + 1))

    if correct_by_depth is None:
        return depths, S, None

    if isinstance(correct_by_depth, Mapping):
        raise TypeError("correct_by_depth must be a 2-D array when scores_by_depth is a 2-D array.")
    C_raw = np.asarray(correct_by_depth)
    if C_raw.shape != S.shape:
        raise ValueError(
            f"correct_by_depth shape {C_raw.shape} does not match scores_by_depth shape {S.shape}."
        )
    if C_raw.dtype == bool:
        C = C_raw.copy()
    elif np.issubdtype(C_raw.dtype, np.number):
        if not np.all(np.isfinite(C_raw)) or not np.all((C_raw == 0) | (C_raw == 1)):
            raise ValueError("correct_by_depth must contain only boolean or 0/1 values.")
        C = C_raw.astype(bool)
    else:
        raise ValueError("correct_by_depth must be boolean or 0/1 numeric array.")
    return depths, S, C


def _exit_indices_for_threshold(crit: np.ndarray, oracle_col: int, lam: float) -> np.ndarray:
    """Return 0-based exit depth column index in [0, oracle_col] for each sample."""
    n = crit.shape[0]
    if oracle_col == 0 or not math.isfinite(lam):
        if not math.isfinite(lam) and lam > 0:
            return np.full(n, oracle_col, dtype=np.int64)
        return np.zeros(n, dtype=np.int64)
    pm = np.maximum.accumulate(crit[:, :oracle_col], axis=1)
    return np.sum(pm < lam, axis=1, dtype=np.int64)


def _excess_error_loss_matrix(
    crit: np.ndarray,
    corr: np.ndarray,
    oracle_col: int,
    grid: np.ndarray,
) -> np.ndarray:
    """Compute binary excess-error loss matrix of shape (n, m) across grid."""
    n = crit.shape[0]
    m = grid.size
    oracle_correct = corr[:, oracle_col]
    L = np.zeros((n, m), dtype=np.float64)
    if oracle_col == 0:
        return L
    pm = np.maximum.accumulate(crit[:, :oracle_col], axis=1)
    rows = np.arange(n, dtype=np.int64)
    chunk = 64
    for start in range(0, m, chunk):
        end = min(start + chunk, m)
        lam_slice = grid[start:end]
        # exit_idx shape: (n, end - start)
        exit_idx = np.sum(pm[:, None, :] < lam_slice[None, :, None], axis=2, dtype=np.int64)
        stopped_correct = corr[rows[:, None], exit_idx]
        L[:, start:end] = (oracle_correct[:, None] & (~stopped_correct)).astype(np.float64)
    return L


def _compute_ltt_pvalues(L: np.ndarray, alpha: float, bound: str) -> np.ndarray:
    """Finite-sample p-values for H0: E[L(lam)] > alpha across all columns."""
    n, m = L.shape
    pvals = np.empty(m, dtype=np.float64)
    cdf_cache: dict[int, float] = {}
    counts = np.rint(L.sum(axis=0)).astype(np.int64)
    for j in range(m):
        k = int(counts[j])
        r_hat = k / float(n)
        if bound in ("clopper_pearson", "binomial"):
            pv = cdf_cache.get(k)
            if pv is None:
                pv = _binom_cdf(k, n, alpha)
                cdf_cache[k] = pv
            pvals[j] = pv
        else:
            gap = max(alpha - r_hat, 0.0)
            p_h = math.exp(-2.0 * n * gap * gap) if r_hat < alpha else 1.0
            if bound == "hoeffding":
                pvals[j] = p_h
            else:
                bc = cdf_cache.get(k)
                if bc is None:
                    bc = _binom_cdf(k, n, alpha)
                    cdf_cache[k] = bc
                p_b = min(1.0, math.e * bc)
                pvals[j] = p_b if bound == "bentkus" else min(p_h, p_b)
    return pvals


def _apply_ltt_correction(pvals: np.ndarray, delta: float, correction: str) -> np.ndarray:
    """Return boolean mask over ascending grid accepted under FWER <= delta."""
    m = pvals.size
    mask = np.zeros(m, dtype=bool)
    if correction == "bonferroni":
        mask = pvals <= (delta / m)
    elif correction == "holm":
        order = np.argsort(pvals, kind="mergesort")
        for rank, idx in enumerate(order):
            if pvals[idx] <= delta / (m - rank):
                mask[idx] = True
            else:
                break
    else:  # fixed_sequence: test strictly from highest lambda (m-1) downward
        for j in range(m - 1, -1, -1):
            if pvals[j] <= delta:
                mask[j] = True
            else:
                break
    return mask


class ConformalEarlyExit:
    """Venn-Abers calibrated early-exit controller for looped/adaptive-depth models.

    Fits Inductive Venn-Abers calibrators on a calibration split (per depth or
    via single-depth zero-shot transfer) and selects a stopping threshold
    ``lambda_hat_`` using either Conformal Risk Control (CRC) or Learn-Then-Test
    (LTT) to control excess error relative to the oracle/maximum depth.

    Parameters
    ----------
    alpha : float, default=0.01
        Target excess-error risk level in ``(0, 1)``.
    mode : {"crc", "ltt"}, default="crc"
        Risk-control engine:
        - ``"crc"``: Conformal Risk Control (expected excess error ``<= alpha``).
        - ``"ltt"``: Learn-Then-Test (high-probability ``1 - delta`` guarantee
          that true excess error ``<= alpha``).
    delta : float, default=0.05
        FWER failure probability in ``(0, 1)`` used when ``mode="ltt"``.
    ltt_bound : {"clopper_pearson", "binomial", "hb", "hoeffding", "bentkus"}, default="clopper_pearson"
        Finite-sample p-value bound for ``mode="ltt"``.
    ltt_correction : {"fixed_sequence", "holm", "bonferroni"}, default="fixed_sequence"
        Multiple-testing correction for ``mode="ltt"``. ``"fixed_sequence"``
        tests thresholds from largest (``1.0``) downward without peeking.
    merge : {"log", "brier"}, default="log"
        Venn-Abers minimax probability combination rule for ``p_reg``.
    criterion : {"p0", "p_reg"}, default="p0"
        Probability signal compared against ``lambda_hat_`` for early exit.
        ``"p0"`` uses the conservative Venn-Abers lower probability.
    transfer_depth : hashable, "pooled", or None, default=None
        If ``None``, fits a separate Venn-Abers calibrator per depth. If a
        depth key is given (e.g. ``3``), fits one shared calibrator on that
        depth and transfers it across all depths (including unseen depths). If
        ``"pooled"``, fits one shared calibrator across all calibration depths.
    oracle_depth : hashable or None, default=None
        Reference depth defining the oracle target and maximum exit depth.
        Defaults to the deepest depth in ``fit``.
    n_grid : int, default=501
        Number of candidate threshold points in ``[grid_min, 1.0]``.
    grid_min : float, default=0.5
        Smallest candidate threshold in ``(0, 1)``.
    va_split : float, default=0.35
        Fraction of calibration samples reserved exclusively for fitting the
        Venn-Abers isotonic calibrators; the remaining disjoint ``1 - va_split``
        samples are held untouched for exact CRC/LTT threshold selection. Set
        to ``0.0`` to disable internal splitting.
    monotone_envelope : bool, default=True
        In ``mode="crc"``, take the backward monotone upper envelope of
        per-sample losses along the threshold grid so non-monotone looping
        trajectories remain covered by CRC theory.
    random_state : int or None, default=0
        Seed controlling the disjoint internal VA / risk calibration split.
    use_numba : bool or None, default=None
        Passed to the internal Venn-Abers kernel.
    """

    def __init__(
        self,
        alpha: float = 0.01,
        mode: str = "crc",
        delta: float = 0.05,
        *,
        ltt_bound: str = "clopper_pearson",
        ltt_correction: str = "fixed_sequence",
        merge: str = "log",
        criterion: str = "p0",
        transfer_depth: Any = None,
        oracle_depth: Any = None,
        n_grid: int = 501,
        grid_min: float = 0.5,
        va_split: float = 0.35,
        monotone_envelope: bool = True,
        random_state: int | None = 0,
        use_numba: bool | None = None,
    ) -> None:
        self.alpha = _check_alpha(alpha)
        self.mode = _check_mode(mode)
        self.delta = _check_alpha(delta)
        self.ltt_bound = _check_ltt_bound(ltt_bound)
        self.ltt_correction = _check_ltt_correction(ltt_correction)
        self.merge = _check_merge(merge)
        self.criterion = _check_criterion(criterion)
        self.transfer_depth = transfer_depth
        self.oracle_depth = oracle_depth
        n_grid_i = int(n_grid)
        if n_grid_i < 2:
            raise ValueError(f"n_grid must be >= 2, got {n_grid!r}.")
        self.n_grid = n_grid_i
        gmin = float(grid_min)
        if not (math.isfinite(gmin) and 0.0 <= gmin < 1.0):
            raise ValueError(f"grid_min must lie in [0, 1), got {grid_min!r}.")
        self.grid_min = gmin
        vs = float(va_split)
        if not (math.isfinite(vs) and 0.0 <= vs < 1.0):
            raise ValueError(f"va_split must lie in [0, 1), got {va_split!r}.")
        self.va_split = vs
        self.monotone_envelope = bool(monotone_envelope)
        self.random_state = random_state
        self.use_numba = use_numba

        self.depths_: tuple[Any, ...] | None = None
        self.candidate_depths_: tuple[Any, ...] | None = None
        self.oracle_depth_: Any = None
        self.calibrators_: dict[Any, _IVAP] | None = None
        self.shared_calibrator_: _IVAP | None = None
        self.va_indices_: np.ndarray | None = None
        self.risk_indices_: np.ndarray | None = None
        self.grid_: np.ndarray | None = None
        self.empirical_risks_: np.ndarray | None = None
        self.upper_bounds_: np.ndarray | None = None
        self.p_values_: np.ndarray | None = None
        self.valid_mask_: np.ndarray | None = None
        self.valid_lambdas_: np.ndarray | None = None
        self.lambda_hat_: float | None = None
        self.n_calibration_: int | None = None
        self.n_risk_: int | None = None
        self._risk_losses: np.ndarray | None = None

    def _check_fitted(self) -> None:
        if self.lambda_hat_ is None or self.grid_ is None:
            raise RuntimeError("Call fit() before predicting or thresholding.")

    def _calibrate_probs(self, S: np.ndarray, depths: tuple[Any, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Map raw scores (n, K) across depths to calibrated (p0, p1, p_reg)."""
        n, k = S.shape
        p0 = np.empty((n, k), dtype=np.float64)
        p1 = np.empty((n, k), dtype=np.float64)
        if self.shared_calibrator_ is not None:
            flat_pair = self.shared_calibrator_.predict_p0_p1(S.ravel())
            p0 = flat_pair[:, 0].reshape(n, k)
            p1 = flat_pair[:, 1].reshape(n, k)
        else:
            assert self.calibrators_ is not None
            for col_idx, d in enumerate(depths):
                if d not in self.calibrators_:
                    raise ValueError(
                        f"Depth {d!r} was not calibrated; use transfer_depth for unseen depths."
                    )
                pair = self.calibrators_[d].predict_p0_p1(S[:, col_idx])
                p0[:, col_idx] = pair[:, 0]
                p1[:, col_idx] = pair[:, 1]
        p_reg = _merge(p0, p1, self.merge)
        return p0, p1, p_reg

    def _select_threshold(
        self,
        L: np.ndarray,
        grid: np.ndarray,
        alpha: float,
        mode: str,
        delta: float,
    ) -> dict[str, Any]:
        n_r = L.shape[0]
        emp = L.mean(axis=0)
        if mode == "crc":
            L_eff = np.maximum.accumulate(L[:, ::-1], axis=1)[:, ::-1] if self.monotone_envelope else L
            ub = (L_eff.sum(axis=0) + 1.0) / float(n_r + 1)
            ok = np.flatnonzero(ub <= alpha + 1e-15)
            lam_hat = float(grid[int(ok[0])]) if ok.size > 0 else math.inf
            return {
                "empirical_risks": emp,
                "upper_bounds": ub,
                "p_values": None,
                "valid_mask": ok if ok.size > 0 else np.array([], dtype=np.int64),
                "valid_lambdas": grid[ok],
                "lambda_hat": lam_hat,
            }
        pvals = _compute_ltt_pvalues(L, alpha, self.ltt_bound)
        mask = _apply_ltt_correction(pvals, delta, self.ltt_correction)
        valid_lams = grid[mask]
        lam_hat = float(np.min(valid_lams)) if valid_lams.size > 0 else math.inf
        return {
            "empirical_risks": emp,
            "upper_bounds": None,
            "p_values": pvals,
            "valid_mask": mask,
            "valid_lambdas": valid_lams,
            "lambda_hat": lam_hat,
        }

    def fit(
        self,
        scores_by_depth: Mapping[Any, Any] | np.ndarray,
        correct_by_depth: Mapping[Any, Any] | np.ndarray,
        alpha: float | None = None,
        mode: str | None = None,
        delta: float | None = None,
    ) -> ConformalEarlyExit:
        """Fit Venn-Abers calibrators and calibrate the early-exit threshold.

        Parameters
        ----------
        scores_by_depth : Mapping[depth, array-like] or ndarray of shape (n, K)
            Raw model confidence scores per depth on the held-out calibration split.
        correct_by_depth : Mapping[depth, array-like] or ndarray of shape (n, K)
            Binary/boolean correctness labels per depth on the calibration split.
        alpha : float or None, default=None
            Optional override for target excess-error risk level in ``(0, 1)``.
        mode : {"crc", "ltt"} or None, default=None
            Optional override for risk-control mode.
        delta : float or None, default=None
            Optional override for LTT FWER failure probability in ``(0, 1)``.
        """
        state_attrs = (
            "alpha",
            "mode",
            "delta",
            "depths_",
            "candidate_depths_",
            "oracle_depth_",
            "calibrators_",
            "shared_calibrator_",
            "va_indices_",
            "risk_indices_",
            "grid_",
            "empirical_risks_",
            "upper_bounds_",
            "p_values_",
            "valid_mask_",
            "valid_lambdas_",
            "lambda_hat_",
            "n_calibration_",
            "n_risk_",
            "_risk_losses",
        )
        saved = {k: getattr(self, k) for k in state_attrs}
        try:
            a = self.alpha if alpha is None else _check_alpha(alpha)
            m = self.mode if mode is None else _check_mode(mode)
            d_val = self.delta if delta is None else _check_alpha(delta)

            depths, S, C = _normalize_depth_inputs(scores_by_depth, correct_by_depth)
            assert C is not None
            n = S.shape[0]

            oracle_d = depths[-1] if self.oracle_depth is None else self.oracle_depth
            if oracle_d not in depths:
                raise ValueError(f"oracle_depth={oracle_d!r} not found in calibration depths {depths}.")
            cand_indices = [idx for idx, dv in enumerate(depths) if dv <= oracle_d]
            cand_depths = tuple(depths[idx] for idx in cand_indices)
            S_cand = S[:, cand_indices]
            C_cand = C[:, cand_indices]
            oracle_col = len(cand_depths) - 1

            # Partition calibration samples into disjoint VA-fit and risk-calibration splits
            if self.va_split > 0.0 and n >= 4:
                n_va = int(round(self.va_split * n))
                n_va = max(2, min(n - 2, n_va))
                perm = np.random.default_rng(self.random_state).permutation(n)
                va_idx = np.sort(perm[:n_va])
                risk_idx = np.sort(perm[n_va:])
            else:
                va_idx = np.arange(n, dtype=np.int64)
                risk_idx = np.arange(n, dtype=np.int64)

            calibrators: dict[Any, _IVAP] | None = None
            shared_cal: _IVAP | None = None
            if self.transfer_depth is None:
                calibrators = {}
                for col_idx, dv in enumerate(cand_depths):
                    calibrators[dv] = _IVAP(self.merge).fit(
                        S_cand[va_idx, col_idx], C_cand[va_idx, col_idx], use_numba=self.use_numba
                    )
            elif self.transfer_depth == "pooled":
                shared_cal = _IVAP(self.merge).fit(
                    S_cand[va_idx].ravel(), C_cand[va_idx].ravel(), use_numba=self.use_numba
                )
            else:
                if self.transfer_depth not in depths:
                    raise ValueError(
                        f"transfer_depth={self.transfer_depth!r} not found in calibration depths {depths}."
                    )
                t_col = depths.index(self.transfer_depth)
                shared_cal = _IVAP(self.merge).fit(
                    S[va_idx, t_col], C[va_idx, t_col], use_numba=self.use_numba
                )

            self.calibrators_ = calibrators
            self.shared_calibrator_ = shared_cal
            p0_risk, _, p_reg_risk = self._calibrate_probs(S_cand[risk_idx], cand_depths)
            crit_risk = p0_risk if self.criterion == "p0" else p_reg_risk

            grid = np.linspace(self.grid_min, 1.0, self.n_grid, dtype=np.float64)
            L_risk = _excess_error_loss_matrix(crit_risk, C_cand[risk_idx], oracle_col, grid)
            sel = self._select_threshold(L_risk, grid, a, m, d_val)

            self.alpha = a
            self.mode = m
            self.delta = d_val
            self.depths_ = depths
            self.candidate_depths_ = cand_depths
            self.oracle_depth_ = oracle_d
            self.va_indices_ = va_idx
            self.risk_indices_ = risk_idx
            self.grid_ = grid
            self.empirical_risks_ = sel["empirical_risks"]
            self.upper_bounds_ = sel["upper_bounds"]
            self.p_values_ = sel["p_values"]
            self.valid_mask_ = sel["valid_mask"]
            self.valid_lambdas_ = sel["valid_lambdas"]
            self.lambda_hat_ = sel["lambda_hat"]
            self.n_calibration_ = n
            self.n_risk_ = int(risk_idx.size)
            self._risk_losses = L_risk
        except Exception:
            for k, v in saved.items():
                setattr(self, k, v)
            raise
        return self

    def threshold(
        self,
        alpha: float | None = None,
        mode: str | None = None,
        delta: float | None = None,
    ) -> float:
        """Compute stopping threshold ``lambda_hat`` from cached calibration losses."""
        self._check_fitted()
        assert self._risk_losses is not None and self.grid_ is not None
        a = self.alpha if alpha is None else _check_alpha(alpha)
        m = self.mode if mode is None else _check_mode(mode)
        d_val = self.delta if delta is None else _check_alpha(delta)
        sel = self._select_threshold(self._risk_losses, self.grid_, a, m, d_val)
        return float(sel["lambda_hat"])

    def predict_proba_by_depth(
        self,
        scores_by_depth: Mapping[Any, Any] | np.ndarray,
    ) -> dict[Any, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Return calibrated ``(p0, p1, p_reg)`` arrays for every provided depth."""
        self._check_fitted()
        depths, S, _ = _normalize_depth_inputs(scores_by_depth, default_depths=self.depths_)
        p0, p1, p_reg = self._calibrate_probs(S, depths)
        return {d: (p0[:, i], p1[:, i], p_reg[:, i]) for i, d in enumerate(depths)}

    def predict_exit(
        self,
        scores_by_depth: Mapping[Any, Any] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Predict adaptive exit depths and calibrated probabilities on test scores.

        Parameters
        ----------
        scores_by_depth : Mapping[depth, array-like] or ndarray of shape (n, K)
            Raw confidence scores across depths for test samples.

        Returns
        -------
        exit_depth : ndarray of shape (n,)
            Selected early-exit depth per sample.
        p0 : ndarray of shape (n,)
            Venn-Abers lower probability at the selected exit depth.
        p1 : ndarray of shape (n,)
            Venn-Abers upper probability at the selected exit depth.
        p_reg : ndarray of shape (n,)
            Minimax-regularized Venn-Abers probability at the selected exit depth.
        loops_saved_pct : float
            Percentage of loop passes saved relative to the oracle/max depth.
        """
        self._check_fitted()
        assert self.lambda_hat_ is not None
        depths, S, _ = _normalize_depth_inputs(scores_by_depth, default_depths=self.depths_)
        if self.oracle_depth_ in depths:
            eval_cols = [i for i, d in enumerate(depths) if d <= self.oracle_depth_]
        else:
            eval_cols = list(range(len(depths)))
        eval_depths = tuple(depths[i] for i in eval_cols)
        S_eval = S[:, eval_cols]
        p0_all, p1_all, preg_all = self._calibrate_probs(S_eval, eval_depths)
        crit = p0_all if self.criterion == "p0" else preg_all

        oracle_col = len(eval_depths) - 1
        exit_idx = _exit_indices_for_threshold(crit, oracle_col, self.lambda_hat_)
        rows = np.arange(S_eval.shape[0], dtype=np.int64)

        depths_arr = np.asarray(eval_depths)
        exit_depth = depths_arr[exit_idx]
        p0_out = p0_all[rows, exit_idx]
        p1_out = p1_all[rows, exit_idx]
        preg_out = preg_all[rows, exit_idx]

        ref_depth = float(eval_depths[-1])
        loops_saved_pct = (
            100.0 * (1.0 - float(np.mean(exit_depth.astype(np.float64))) / ref_depth)
            if ref_depth > 0.0
            else 0.0
        )
        return exit_depth, p0_out, p1_out, preg_out, float(loops_saved_pct)

    def evaluate(
        self,
        scores_by_depth: Mapping[Any, Any] | np.ndarray,
        correct_by_depth: Mapping[Any, Any] | np.ndarray,
    ) -> dict[str, Any]:
        """Evaluate sealed-test accuracy, excess error, loop savings, and ECE."""
        self._check_fitted()
        depths, S, C = _normalize_depth_inputs(
            scores_by_depth, correct_by_depth, default_depths=self.depths_
        )
        assert C is not None
        if self.oracle_depth_ in depths:
            eval_cols = [i for i, d in enumerate(depths) if d <= self.oracle_depth_]
        else:
            eval_cols = list(range(len(depths)))
        eval_depths = tuple(depths[i] for i in eval_cols)
        exit_depth, p0, p1, p_reg, loops_saved_pct = self.predict_exit(scores_by_depth)

        depth_to_col = {d: i for i, d in enumerate(eval_depths)}
        exit_cols = np.array([depth_to_col[d] for d in exit_depth.tolist()], dtype=np.int64)
        rows = np.arange(S.shape[0], dtype=np.int64)
        C_eval = C[:, eval_cols]
        exit_correct = C_eval[rows, exit_cols]
        oracle_correct = C_eval[:, -1]

        acc = float(np.mean(exit_correct))
        oracle_acc = float(np.mean(oracle_correct))
        excess_error = float(np.mean(oracle_correct & (~exit_correct)))
        avoided_overthink = float(np.mean((~oracle_correct) & exit_correct))
        avg_loops = float(np.mean(exit_depth.astype(np.float64)))

        # Per-depth ECE (15-bin) for raw vs Venn-Abers across all provided depths
        p0_all, _, preg_all = self._calibrate_probs(S, depths)
        ece_raw: dict[Any, float] = {}
        ece_va: dict[Any, float] = {}
        for col_idx, d in enumerate(depths):
            y_d = C[:, col_idx].astype(np.float64)
            ece_raw[d] = _ece_15bin(np.clip(S[:, col_idx], 0.0, 1.0), y_d)
            ece_va[d] = _ece_15bin(preg_all[:, col_idx], y_d)

        return {
            "acc": acc,
            "oracle_acc": oracle_acc,
            "acc_delta_pp": 100.0 * (acc - oracle_acc),
            "excess_error": excess_error,
            "avoided_overthink": avoided_overthink,
            "avg_loops": avg_loops,
            "loops_saved_pct": loops_saved_pct,
            "lambda_hat": float(self.lambda_hat_) if self.lambda_hat_ is not None else math.inf,
            "mean_epistemic_width": float(np.mean(p1 - p0)),
            "ece_raw_by_depth": ece_raw,
            "ece_va_by_depth": ece_va,
        }


def _ece_15bin(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Compute equal-width 15-bin Expected Calibration Error in pure NumPy."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = probs.shape[0]
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        in_bin = (probs >= lo) & (probs <= hi if b == n_bins - 1 else probs < hi)
        cnt = int(np.sum(in_bin))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y[in_bin])) - float(np.mean(probs[in_bin])))
    return float(ece)
