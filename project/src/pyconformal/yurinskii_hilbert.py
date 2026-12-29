"""Yurinskii (1991) anisotropic Hilbert-space large-deviation tail utilities
and determinant-one volume-normalized split conformal predictor.

Primary source:
  V. V. Yurinskii (1991), "On the asymptotics of large deviations in Hilbert space. I",
  Teoriya Veroyatnostei i ee Primeneniya, 36(1):78-92 (Math-Net.ru ID: tvp2563).

Copyright © 2026 Valery Manokhin.
"""

from __future__ import annotations

import inspect
import math
from typing import Optional

import numpy as np

from pyconformal._quantile import _check_alpha, conformal_quantile

__all__ = [
    "yurinskii_spectral_constant",
    "yurinskii_tail_probability",
    "yurinskii_tail_radius",
    "YurinskiiHilbertCP",
]


def _validate_eigenvalues(eigenvalues: np.ndarray) -> np.ndarray:
    raw = np.asarray(eigenvalues, dtype=float).ravel()
    if raw.size == 0 or not np.all(np.isfinite(raw)):
        raise ValueError("eigenvalues must be a non-empty array of finite numbers.")
    eigs = np.sort(np.maximum(raw, 0.0))[::-1]
    if eigs[0] <= 0.0:
        raise ValueError("eigenvalues must contain at least one strictly positive value.")
    return eigs


def yurinskii_spectral_constant(eigenvalues: np.ndarray, clip_ratio: float = 0.9995) -> float:
    """Compute Yurinskii (1991) Eq. (1.12) multiplicative spectral constant for
    a simple leading eigenvalue:

    .. math::

        K(\\Sigma) = \\prod_{j \\ge 2} (1 - \\lambda_j / \\lambda_1)^{-1/2}.
    """
    cr = float(clip_ratio)
    if not math.isfinite(cr) or not (0.0 < cr < 1.0):
        raise ValueError("clip_ratio must lie strictly in (0, 1).")
    eigs = _validate_eigenvalues(eigenvalues)
    if len(eigs) == 1:
        return 1.0
    ratios = np.clip(eigs[1:] / eigs[0], 0.0, cr)
    log_k = -0.5 * float(np.sum(np.log1p(-ratios)))
    return float(math.exp(log_k)) if log_k < 709.0 else math.inf


def yurinskii_tail_probability(radius: float, eigenvalues: np.ndarray) -> float:
    """Evaluate Yurinskii (1991) Eq. (1.12) asymptotic Hilbert Gaussian tail ``P(||Z|| >= r)``."""
    r = float(radius)
    if math.isnan(r):
        raise ValueError("radius must not be NaN.")
    eigs = _validate_eigenvalues(eigenvalues)
    lam1 = float(eigs[0])
    if r <= 1e-12:
        return 1.0
    if not math.isfinite(r):
        return 0.0
    K_const = yurinskii_spectral_constant(eigs)
    if not math.isfinite(K_const):
        return 1.0
    exponent = -(r * r) / (2.0 * lam1)
    log_val = (
        math.log(2.0)
        + math.log(K_const)
        + 0.5 * math.log(lam1)
        - 0.5 * math.log(2.0 * math.pi)
        - math.log(r)
        + exponent
    )
    if log_val >= 0.0:
        return 1.0
    return float(math.exp(log_val)) if log_val > -745.0 else 0.0


def yurinskii_tail_radius(alpha: float, eigenvalues: np.ndarray) -> float:
    """Invert Yurinskii (1991) Eq. (1.12) via bisection for the ``(1 - alpha)`` norm radius."""
    a = _check_alpha(alpha)
    eigs = _validate_eigenvalues(eigenvalues)
    sqrt_lam1 = math.sqrt(float(eigs[0]))
    lo = sqrt_lam1 * 0.25
    hi = sqrt_lam1 * 25.0
    while lo > 1e-12 * sqrt_lam1 and yurinskii_tail_probability(lo, eigs) <= a:
        lo *= 0.5
    while hi < 1e6 * sqrt_lam1 and yurinskii_tail_probability(hi, eigs) > a:
        hi *= 2.0
    for _ in range(96):
        mid = 0.5 * (lo + hi)
        if yurinskii_tail_probability(mid, eigs) > a:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


class YurinskiiHilbertCP:
    """Volume-normalized anisotropic Hilbert split conformal predictor.

    Given high-dimensional or functional residuals ``R`` in ``R^d``:

    1. Fits a ridge-regularized residual covariance ``Sigma_reg`` on a proper
       training split.
    2. Forms the determinant-one spectral whitening map
       ``W = det(Lambda)^{1/(2d)} Lambda^{-1/2} V^T`` so that ellipsoidal
       prediction sets have unit-determinant geometry directly comparable to
       Euclidean balls.
    3. Calibrates the exact distribution-free split-conformal quantile
       ``q_{1-alpha}`` on calibration scores ``s_i = ||W R_i||_2`` via exact
       rational conformal rank arithmetic, guaranteeing exact finite-sample
       marginal coverage ``>= 1 - alpha`` under exchangeability with zero
       Gaussianity assumptions.

    Parameters
    ----------
    alpha : float, default=0.10
        Target miscoverage level strictly in ``(0, 1)``.
    shrinkage : float, default=0.10
        Shrinkage intensity toward ``(tr(Sigma) / d) * I`` in ``[0, 1]``.
    eig_floor : float, default=1e-6
        Strictly positive eigenvalue floor applied after eigendecomposition.

    References
    ----------
    Yurinskii, V. V. (1991). On the asymptotics of large deviations in Hilbert
    space. I. Theory of Probability and Its Applications, 36(1), 78-92.
    """

    def __init__(self, alpha: float = 0.10, shrinkage: float = 0.10, eig_floor: float = 1e-6) -> None:
        a = _check_alpha(alpha)
        sh = float(shrinkage)
        if not math.isfinite(sh) or not (0.0 <= sh <= 1.0):
            raise ValueError("shrinkage must lie in [0, 1].")
        ef = float(eig_floor)
        if not math.isfinite(ef) or ef <= 0.0:
            raise ValueError("eig_floor must be finite and strictly positive.")
        self.alpha = a
        self.shrinkage = sh
        self.eig_floor = ef

        self.eigenvalues_: Optional[np.ndarray] = None
        self.eigenvectors_: Optional[np.ndarray] = None
        self.scale_vec_: Optional[np.ndarray] = None
        self.quantile_: Optional[float] = None
        self.K_sigma_: Optional[float] = None

    def get_params(self, deep: bool = False) -> dict:
        names = [p for p in inspect.signature(type(self).__init__).parameters if p != "self"]
        return {n: getattr(self, n) for n in names}

    def set_params(self, **params) -> "YurinskiiHilbertCP":
        valid = self.get_params()
        for k in params:
            if k not in valid:
                raise ValueError(f"Unknown parameter {k!r} for {type(self).__name__}.")
        fresh = type(self)(**{**valid, **params})
        self.__dict__.clear()
        self.__dict__.update(fresh.__dict__)
        return self

    def fit_metric(self, train_residuals: np.ndarray) -> "YurinskiiHilbertCP":
        """Estimate the determinant-one anisotropic spectral metric on proper training residuals."""
        R = np.asarray(train_residuals, dtype=float)
        if R.ndim != 2 or R.shape[0] < 2 or R.shape[1] < 1:
            raise ValueError("train_residuals must be a 2D array with shape (n_train, d), n_train >= 2, d >= 1.")
        if not np.all(np.isfinite(R)):
            raise ValueError("train_residuals must contain only finite values.")
        n, d = R.shape
        cov = (R.T @ R) / max(n - 1, 1)
        tr_avg = float(np.trace(cov)) / d
        cov_reg = (1.0 - self.shrinkage) * cov + self.shrinkage * tr_avg * np.eye(d, dtype=float)
        cov_reg = 0.5 * (cov_reg + cov_reg.T)
        evals, evecs = np.linalg.eigh(cov_reg)
        evals = np.maximum(evals, self.eig_floor)

        geom_mean = math.exp(float(np.mean(np.log(evals))))
        self.eigenvalues_ = evals
        self.eigenvectors_ = evecs
        self.scale_vec_ = np.sqrt(geom_mean / evals)  # det(diag(scale_vec_)) == 1.0
        self.K_sigma_ = yurinskii_spectral_constant(evals)
        self.quantile_ = None
        return self

    def score(self, residuals: np.ndarray) -> np.ndarray:
        """Compute anisotropic Yurinskii--Hilbert nonconformity scores ``||W R||_2``."""
        if self.eigenvectors_ is None or self.scale_vec_ is None:
            raise RuntimeError("Call fit_metric() before score().")
        R = np.asarray(residuals, dtype=float)
        if R.ndim == 1:
            R = R[None, :]
        if R.ndim != 2 or R.shape[0] == 0:
            raise ValueError("residuals must be a non-empty 1D or 2D array.")
        d = self.eigenvectors_.shape[0]
        if R.shape[1] != d:
            raise ValueError(f"Expected {d} residual coordinates, got {R.shape[1]}.")
        if not np.all(np.isfinite(R)):
            raise ValueError("residuals must contain only finite values.")
        proj = (R @ self.eigenvectors_) * self.scale_vec_[None, :]
        return np.linalg.norm(proj, axis=1)

    def calibrate(self, cal_residuals: np.ndarray) -> "YurinskiiHilbertCP":
        """Calibrate exact finite-sample split-conformal quantile on calibration residuals."""
        s_cal = self.score(cal_residuals)
        self.quantile_ = conformal_quantile(s_cal, self.alpha)
        return self

    def is_covered(self, test_residuals: np.ndarray) -> np.ndarray:
        """Return boolean coverage mask for test residuals against the calibrated ellipsoid."""
        if self.quantile_ is None:
            raise RuntimeError("Call calibrate() before is_covered().")
        return self.score(test_residuals) <= self.quantile_
