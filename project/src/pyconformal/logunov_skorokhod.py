"""Logunov (1991) Skorokhod ``J_1`` time-warped functional conformal predictor
for discontinuous jump and changepoint trajectories.

Primary source:
  S. L. Logunov (1991), "On an estimate of the convergence rate in the invariance
  principle in the Skorokhod metric", Zhurnal Vychislitel'noi Matematiki i
  Matematicheskoi Fiziki (ZVMMF), 31(8):1211-1220 (Math-Net.ru ID: zvmmf3039).

Copyright © 2026 Valery Manokhin.
"""

from __future__ import annotations

import inspect
import math
from typing import Optional

import numpy as np

from pyconformal._quantile import _check_alpha, conformal_quantile

__all__ = [
    "skorokhod_j1_distance",
    "LogunovSkorokhodCP",
]


def skorokhod_j1_distance(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    max_shift: int = 3,
    time_weight: float = 1.0,
) -> float:
    """Bounded-shift discrete Skorokhod ``J_1`` distance between two 1D cadlag
    trajectories on ``[0, 1]`` using symmetric monotone dynamic programming
    within ``+-max_shift`` grid steps, fixing endpoints ``(0, 0)`` and ``(T-1, T-1)``.

    Parameters
    ----------
    y_true, y_pred : array-like of shape (T,)
        Finite 1D trajectories of equal length ``T >= 2``.
    max_shift : int, default=3
        Maximum local index lag ``|j - i| <= max_shift`` (``max_shift == 0``
        reduces exactly to the uniform ``L_inf`` distance).
    time_weight : float, default=1.0
        Penalty weight on normalized time distortion ``|i - j| / (T - 1)``.
    """
    f = np.asarray(y_true, dtype=float).ravel()
    g = np.asarray(y_pred, dtype=float).ravel()
    if len(f) != len(g) or len(f) < 2:
        raise ValueError("y_true and y_pred must be 1D arrays of equal length >= 2.")
    if not (np.all(np.isfinite(f)) and np.all(np.isfinite(g))):
        raise ValueError("y_true and y_pred must contain only finite values.")
    if int(max_shift) < 0 or isinstance(max_shift, bool):
        raise ValueError("max_shift must be a non-negative integer.")
    tw = float(time_weight)
    if not math.isfinite(tw) or tw < 0.0:
        raise ValueError("time_weight must be finite and >= 0.0.")

    T = len(f)
    ms = min(int(max_shift), T - 1)
    if ms == 0:
        return float(np.max(np.abs(f - g)))

    inv_T = 1.0 / (T - 1)
    width = 2 * ms + 1
    dp = np.full((T, width), math.inf, dtype=float)
    dp[0, ms] = abs(float(f[0] - g[0]))

    for i in range(T):
        fi = float(f[i])
        for s_idx in range(width):
            j = i + (s_idx - ms)
            if j < 0 or j >= T:
                continue
            if i == 0 and j == 0:
                continue
            local_cost = max(abs(fi - float(g[j])), tw * abs(i - j) * inv_T)
            best_prev = math.inf
            # Three monotone predecessors: (i-1, j-1), (i-1, j), (i, j-1)
            if i > 0 and j > 0:
                prev = dp[i - 1, s_idx]
                if prev < best_prev:
                    best_prev = prev
            if i > 0:
                prev_s = s_idx + 1  # (j - (i - 1)) + ms
                if prev_s < width:
                    prev = dp[i - 1, prev_s]
                    if prev < best_prev:
                        best_prev = prev
            if j > 0:
                prev_s = s_idx - 1  # (j - 1 - i) + ms
                if prev_s >= 0:
                    prev = dp[i, prev_s]
                    if prev < best_prev:
                        best_prev = prev
            dp[i, s_idx] = local_cost if local_cost > best_prev else best_prev

    return float(dp[T - 1, ms])


class LogunovSkorokhodCP:
    """Distribution-free functional conformal predictor in the Skorokhod ``J_1``
    metric (Logunov 1991).

    Replaces brittle pointwise ``L_inf`` nonconformity scores with Skorokhod
    ``J_1`` time-warped scores so timing jitter around jumps and changepoints
    does not inflate functional band radii, while preserving exact finite-sample
    split-conformal coverage ``>= 1 - alpha`` under exchangeability.

    Parameters
    ----------
    alpha : float, default=0.10
        Target miscoverage level strictly in ``(0, 1)``.
    max_shift : int, default=3
        Maximum local index shift for monotone dynamic-programming alignment.
    time_weight : float, default=1.0
        Penalty weight on normalized time distortion ``|i - j| / (T - 1)``.

    References
    ----------
    Logunov, S. L. (1991). On an estimate of the convergence rate in the
    invariance principle in the Skorokhod metric. ZVMMF, 31(8), 1211-1220.
    """

    def __init__(self, alpha: float = 0.10, max_shift: int = 3, time_weight: float = 1.0) -> None:
        a = _check_alpha(alpha)
        if int(max_shift) < 0 or isinstance(max_shift, bool):
            raise ValueError("max_shift must be a non-negative integer.")
        tw = float(time_weight)
        if not math.isfinite(tw) or tw < 0.0:
            raise ValueError("time_weight must be finite and >= 0.0.")
        self.alpha = a
        self.max_shift = int(max_shift)
        self.time_weight = tw
        self.quantile_: Optional[float] = None

    def get_params(self, deep: bool = False) -> dict:
        names = [p for p in inspect.signature(type(self).__init__).parameters if p != "self"]
        return {n: getattr(self, n) for n in names}

    def set_params(self, **params) -> "LogunovSkorokhodCP":
        valid = self.get_params()
        for k in params:
            if k not in valid:
                raise ValueError(f"Unknown parameter {k!r} for {type(self).__name__}.")
        fresh = type(self)(**{**valid, **params})
        self.__dict__.clear()
        self.__dict__.update(fresh.__dict__)
        return self

    def score_batch(self, Y_true: np.ndarray, Y_pred: np.ndarray) -> np.ndarray:
        """Compute Skorokhod ``J_1`` scores for a batch of trajectories of shape ``(n, T)``."""
        Yt = np.asarray(Y_true, dtype=float)
        Yp = np.asarray(Y_pred, dtype=float)
        if Yt.shape != Yp.shape or Yt.ndim != 2 or Yt.shape[0] == 0 or Yt.shape[1] < 2:
            raise ValueError("Y_true and Y_pred must be non-empty 2D arrays of matching shape (n, T), T >= 2.")
        if not (np.all(np.isfinite(Yt)) and np.all(np.isfinite(Yp))):
            raise ValueError("Y_true and Y_pred must contain only finite values.")
        return np.array(
            [
                skorokhod_j1_distance(Yt[i], Yp[i], max_shift=self.max_shift, time_weight=self.time_weight)
                for i in range(Yt.shape[0])
            ],
            dtype=float,
        )

    def calibrate(self, Y_cal_true: np.ndarray, Y_cal_pred: np.ndarray) -> "LogunovSkorokhodCP":
        """Calibrate exact finite-sample split-conformal Skorokhod quantile."""
        scores = self.score_batch(Y_cal_true, Y_cal_pred)
        self.quantile_ = conformal_quantile(scores, self.alpha)
        return self

    def is_covered(self, Y_test_true: np.ndarray, Y_test_pred: np.ndarray) -> np.ndarray:
        """Return boolean coverage mask for test trajectories against the calibrated ``J_1`` ball."""
        if self.quantile_ is None:
            raise RuntimeError("Call calibrate() before is_covered().")
        return self.score_batch(Y_test_true, Y_test_pred) <= self.quantile_
