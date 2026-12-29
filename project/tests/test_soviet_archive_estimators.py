"""Unit, cross-validation, adversarial edge-case, and finite-sample coverage
validity tests for the three pure-NumPy archive-derived conformal estimators:

  1. ErmolievMeasureDRO & ErmolievConformalSensitivity (Ermoliev-Gaivoronski 1984)
  2. YurinskiiHilbertCP & Eq. (1.12) tail utilities (Yurinskii 1991)
  3. LogunovSkorokhodCP & skorokhod_j1_distance (Logunov 1991)

Copyright © 2026 Valery Manokhin.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import pyconformal as pc
from pyconformal import (
    ErmolievConformalSensitivity,
    ErmolievMeasureDRO,
    ErmolievSensitivityResult,
    LogunovSkorokhodCP,
    YurinskiiHilbertCP,
    skorokhod_j1_distance,
    yurinskii_spectral_constant,
    yurinskii_tail_probability,
    yurinskii_tail_radius,
)


# ---------------------------------------------------------------------------
# 1. ErmolievMeasureDRO & ErmolievConformalSensitivity
# ---------------------------------------------------------------------------


def test_ermoliev_dro_nesting_and_slack_repair() -> None:
    rng = np.random.default_rng(1984)
    n = 120
    x = rng.normal(0.0, 1.0, size=n)
    losses = np.abs(x) + rng.exponential(0.5, size=n)

    dro = ErmolievMeasureDRO(gamma=1.8)
    wc_band, w_band, sl_band = dro.worst_case_expectation(losses)
    assert abs(float(np.sum(w_band)) - 1.0) < 1e-9
    assert sl_band == 0.0

    # Adding true target moment constraint must weakly tighten worst-case expectation
    m_mean = float(np.mean(x))
    wc_mom, w_mom, sl_mom = dro.worst_case_expectation(
        losses,
        moments=x,
        moment_lo=np.array([m_mean - 0.05]),
        moment_hi=np.array([m_mean + 0.05]),
    )
    assert abs(float(np.sum(w_mom)) - 1.0) < 1e-9
    assert sl_mom == 0.0
    assert wc_mom <= wc_band + 1e-9

    # Deliberately infeasible moment box must trigger minimum-L1 slack repair cleanly
    wc_rep, w_rep, sl_rep = dro.worst_case_expectation(
        losses,
        moments=x,
        moment_lo=np.array([10.0]),
        moment_hi=np.array([10.5]),
    )
    assert abs(float(np.sum(w_rep)) - 1.0) < 1e-9
    assert sl_rep > 1.0
    assert np.isfinite(wc_rep)

    # allow_slack_repair=False must fail closed on infeasible moment box
    with pytest.raises(RuntimeError, match="infeasible"):
        ErmolievMeasureDRO(gamma=1.8, allow_slack_repair=False).worst_case_expectation(
            losses, moments=x, moment_lo=np.array([10.0]), moment_hi=np.array([10.5])
        )


def test_ermoliev_dro_matches_highs_exact() -> None:
    opt = pytest.importorskip("scipy.optimize")
    rng = np.random.default_rng(777)

    for trial in range(12):
        n = int(rng.integers(25, 160))
        k = int(rng.integers(1, 5))
        gamma = float(rng.uniform(1.1, 3.0))
        z = rng.normal(size=n) if trial % 2 == 0 else (rng.random(n) > 0.7).astype(float)
        M = rng.normal(size=(n, k)) * np.array([10.0 ** (j % 3 - 1) for j in range(k)])[None, :]
        base_w = rng.uniform(0.2, 2.0, size=n)
        base_w /= base_w.sum()
        lo = base_w / gamma
        hi = np.minimum(1.0, base_w * gamma)
        m_emp = M.T @ base_w
        if trial < 8:
            # Feasible random moment box containing m_emp
            span = np.std(M, axis=0) * rng.uniform(0.05, 0.4, size=k)
            m_lo, m_hi = m_emp - span, m_emp + span
        else:
            # Deliberately shifted / infeasible moment box to verify exact min-L1 slack repair
            m_lo = m_emp + 6.0 * np.std(M, axis=0)
            m_hi = m_lo + 0.5 * np.std(M, axis=0)

        dro = ErmolievMeasureDRO(gamma=gamma, allow_slack_repair=True)
        val_np, w_np, sl_np = dro.worst_case_expectation(
            z, moments=M, moment_lo=m_lo, moment_hi=m_hi, base_weights=base_w
        )

        # Reference HiGHS solution
        A_eq = np.ones((1, n))
        b_eq = np.array([1.0])
        A_ub = np.vstack([M.T, -M.T])
        b_ub = np.concatenate([m_hi, -m_lo])
        bounds = list(zip(lo.tolist(), hi.tolist()))
        res = opt.linprog(-z, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if res.success:
            assert sl_np == 0.0
            assert abs(val_np - float(-res.fun)) <= 1e-7 * max(1.0, abs(float(-res.fun)))
        else:
            km = A_ub.shape[0]
            rep = opt.linprog(
                np.concatenate([np.zeros(n), np.ones(km)]),
                A_ub=np.hstack([A_ub, -np.eye(km)]),
                b_ub=b_ub,
                A_eq=np.hstack([A_eq, np.zeros((1, km))]),
                b_eq=b_eq,
                bounds=bounds + [(0.0, None)] * km,
                method="highs",
            )
            assert rep.success
            sl_ref = float(np.sum(np.maximum(rep.x[n:], 0.0)))
            assert abs(sl_np - sl_ref) <= 1e-6 * max(1.0, sl_ref)
            res2 = opt.linprog(
                -z,
                A_ub=A_ub,
                b_ub=b_ub + np.maximum(rep.x[n:], 0.0) + 1e-7,
                A_eq=A_eq,
                b_eq=b_eq,
                bounds=bounds,
                method="highs",
            )
            assert res2.success
            assert abs(val_np - float(-res2.fun)) <= 1e-6 * max(1.0, abs(float(-res2.fun)))
        assert np.all(w_np >= lo - 1e-9) and np.all(w_np <= hi + 1e-9)
        assert abs(float(np.sum(w_np)) - 1.0) < 1e-9


def test_ermoliev_conformal_sensitivity_coverage_and_tightening() -> None:
    rng = np.random.default_rng(2026)
    n_cal, n_te = 400, 600
    x_cal = rng.normal(0.0, 1.0, size=n_cal)
    s_cal = np.abs(rng.normal(0.0, 1.0 + 0.3 * np.abs(x_cal), size=n_cal))
    x_te = rng.normal(0.0, 1.0, size=n_te)
    s_te = np.abs(rng.normal(0.0, 1.0 + 0.3 * np.abs(x_te), size=n_te))

    cp_band = ErmolievConformalSensitivity(gamma=1.6, alpha=0.10).fit_calibration(s_cal)
    cp_mom = ErmolievConformalSensitivity(gamma=1.6, alpha=0.10).fit_calibration(
        s_cal,
        cal_moments=np.column_stack([x_cal, x_cal**2]),
        target_moments=np.array([float(np.mean(x_te)), float(np.mean(x_te**2))]),
        target_moment_se=np.array(
            [float(np.std(x_te) / np.sqrt(n_te)), float(np.std(x_te**2) / np.sqrt(n_te))]
        ),
    )
    assert isinstance(cp_mom.result_, ErmolievSensitivityResult)
    assert cp_band.result_ is not None
    assert cp_mom.result_.quantile <= cp_band.result_.quantile + 1e-9
    assert not cp_mom.result_.repaired
    cov = float(np.mean(s_te <= cp_mom.result_.quantile))
    assert cov >= 0.90, f"Expected >=0.90 sensitivity coverage, got {cov:.4f}"

    lo, hi = cp_mom.predict_intervals(np.zeros(5))
    assert np.allclose(hi - lo, 2.0 * cp_mom.result_.quantile)


def test_ermoliev_edge_cases_and_validation() -> None:
    # gamma = 1.0 collapses band to exact empirical base distribution
    z = np.array([1.0, 5.0, 2.0, 4.0, 3.0])
    val, w, sl = ErmolievMeasureDRO(gamma=1.0).worst_case_expectation(z)
    assert abs(val - 3.0) < 1e-12
    assert np.allclose(w, 0.2)
    assert sl == 0.0

    # Small n where w_{n+1} = gamma / (n + gamma) >= alpha -> inf threshold
    cp_small = ErmolievConformalSensitivity(gamma=2.0, alpha=0.10).fit_calibration(np.arange(10.0))
    assert cp_small.result_ is not None
    assert math.isinf(cp_small.result_.quantile)
    assert cp_small.result_.status == "infinite_threshold_small_n"

    # Constant tied scores
    cp_const = ErmolievConformalSensitivity(gamma=1.5, alpha=0.10).fit_calibration(np.full(50, 2.5))
    assert cp_const.result_ is not None and cp_const.result_.quantile == 2.5

    # Invalid inputs fail closed
    with pytest.raises(ValueError):
        ErmolievMeasureDRO(gamma=0.5)
    with pytest.raises(ValueError):
        ErmolievMeasureDRO().worst_case_expectation(np.array([]))
    with pytest.raises(ValueError):
        ErmolievMeasureDRO().worst_case_expectation(np.array([1.0, np.nan]))
    with pytest.raises(ValueError):
        ErmolievMeasureDRO().worst_case_expectation(np.array([1.0, 2.0]), moment_lo=np.array([0.0]))
    with pytest.raises(ValueError):
        ErmolievConformalSensitivity(gamma=1.5, alpha=0.10).fit_calibration(np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        ErmolievConformalSensitivity(delta_moment=0.0)
    with pytest.raises(ValueError):
        ErmolievConformalSensitivity().fit_calibration(np.arange(10.0), cal_moments=np.arange(10.0))
    with pytest.raises(RuntimeError):
        ErmolievConformalSensitivity().predict_intervals(np.zeros(3))


def test_ermoliev_params_and_determinism() -> None:
    rng = np.random.default_rng(11)
    s = np.abs(rng.normal(size=100))
    m = rng.normal(size=(100, 2))
    t = np.array([0.0, 0.0])
    se = np.array([0.1, 0.1])
    a = ErmolievConformalSensitivity(gamma=1.5, alpha=0.10).fit_calibration(s, m, t, se)
    b = ErmolievConformalSensitivity(gamma=1.5, alpha=0.10).fit_calibration(s, m, t, se)
    assert a.result_ is not None and b.result_ is not None
    assert a.result_.quantile == b.result_.quantile
    np.testing.assert_array_equal(a.result_.weights, b.result_.weights)
    assert a.get_params()["gamma"] == 1.5
    assert a.set_params(gamma=2.0).gamma == 2.0
    assert a.result_ is None
    with pytest.raises(ValueError):
        a.set_params(unknown_param=1)


# ---------------------------------------------------------------------------
# 2. YurinskiiHilbertCP & Eq. (1.12) tail utilities
# ---------------------------------------------------------------------------


def test_yurinskii_tail_and_hilbert_cp() -> None:
    d = 48
    eigs = (np.arange(1, d + 1, dtype=float)) ** (-1.8)
    K = yurinskii_spectral_constant(eigs)
    assert K > 1.0

    r_yur = yurinskii_tail_radius(0.01, eigs)
    rng = np.random.default_rng(1991)
    Z = rng.normal(0.0, 1.0, size=(80_000, d)) * np.sqrt(eigs)[None, :]
    r_mc = float(np.quantile(np.linalg.norm(Z, axis=1), 0.99))
    rel_err = abs(r_yur - r_mc) / r_mc
    assert rel_err < 0.03, f"Yurinskii radius error too large: {rel_err:.4f}"

    # Anisotropic Split CP validity & volume-normalized radius reduction vs Euclidean
    R_tr = rng.normal(0.0, 1.0, size=(500, d)) * np.sqrt(eigs)[None, :]
    R_cal = rng.normal(0.0, 1.0, size=(400, d)) * np.sqrt(eigs)[None, :]
    R_te = rng.normal(0.0, 1.0, size=(500, d)) * np.sqrt(eigs)[None, :]

    ycp = YurinskiiHilbertCP(alpha=0.10, shrinkage=0.05).fit_metric(R_tr).calibrate(R_cal)
    assert ycp.quantile_ is not None and ycp.scale_vec_ is not None
    assert abs(float(np.prod(ycp.scale_vec_)) - 1.0) < 1e-6
    cov = float(np.mean(ycp.is_covered(R_te)))
    assert 0.85 <= cov <= 0.96, f"Unexpected marginal coverage: {cov:.4f}"

    q_euc = float(np.quantile(np.linalg.norm(R_cal, axis=1), 0.9025, method="higher"))
    assert ycp.quantile_ < q_euc * 0.75, "Expected substantial anisotropic radius compression"


def test_yurinskii_edge_cases_and_validation() -> None:
    # Single eigenvalue
    assert yurinskii_spectral_constant(np.array([4.0])) == 1.0
    assert yurinskii_tail_probability(0.0, np.array([1.0])) == 1.0
    assert yurinskii_tail_probability(math.inf, np.array([1.0])) == 0.0
    # Extreme alpha tail radius inversion stays accurate (bracket auto-expansion)
    eigs = np.array([4.0, 1.0, 0.5])
    r_ext = yurinskii_tail_radius(1e-10, eigs)
    assert abs(yurinskii_tail_probability(r_ext, eigs) - 1e-10) / 1e-10 < 1e-6

    # d == 1 and n_cal == 1 (inf quantile)
    R_tr = np.array([[1.0], [-1.0], [2.0]])
    ycp1 = YurinskiiHilbertCP(alpha=0.10).fit_metric(R_tr).calibrate(np.array([[0.5]]))
    assert ycp1.scale_vec_ is not None and abs(float(ycp1.scale_vec_[0]) - 1.0) < 1e-12
    assert math.isinf(ycp1.quantile_)
    assert bool(ycp1.is_covered(np.array([[1e6]]))[0])

    # Zero constant residuals
    ycp0 = YurinskiiHilbertCP(alpha=0.10).fit_metric(np.zeros((10, 3))).calibrate(np.zeros((20, 3)))
    assert ycp0.quantile_ == 0.0
    assert np.all(ycp0.is_covered(np.zeros((5, 3))))

    # Fail closed on bad inputs
    with pytest.raises(ValueError):
        yurinskii_spectral_constant(np.array([0.0, 0.0]))
    with pytest.raises(ValueError):
        yurinskii_spectral_constant(np.array([1.0, np.nan]))
    with pytest.raises(ValueError):
        yurinskii_tail_radius(1.0, eigs)
    with pytest.raises(ValueError):
        YurinskiiHilbertCP(eig_floor=0.0)
    with pytest.raises(ValueError):
        YurinskiiHilbertCP().fit_metric(np.array([[1.0, 2.0]]))
    with pytest.raises(ValueError):
        YurinskiiHilbertCP().fit_metric(np.array([[1.0, np.nan], [2.0, 3.0]]))
    with pytest.raises(RuntimeError):
        YurinskiiHilbertCP().score(np.zeros((2, 3)))
    with pytest.raises(RuntimeError):
        YurinskiiHilbertCP().fit_metric(np.eye(3)).is_covered(np.eye(3))
    with pytest.raises(ValueError):
        ycp0.score(np.zeros((2, 4)))


# ---------------------------------------------------------------------------
# 3. LogunovSkorokhodCP & skorokhod_j1_distance
# ---------------------------------------------------------------------------


def test_logunov_skorokhod_j1_cp() -> None:
    T = 60
    t_grid = np.linspace(0.0, 1.0, T)
    f = (t_grid >= 0.50).astype(float) * 3.0
    g = (t_grid >= 0.52).astype(float) * 3.0
    d_inf = float(np.max(np.abs(f - g)))
    d_j1 = skorokhod_j1_distance(f, g, max_shift=3, time_weight=1.0)
    assert d_inf == 3.0
    assert d_j1 < 0.15, f"Expected tiny J1 distance under 1-step jump shift, got {d_j1:.4f}"
    # max_shift=0 must reduce exactly to L_inf
    assert skorokhod_j1_distance(f, g, max_shift=0) == d_inf
    # Symmetry
    assert skorokhod_j1_distance(f, g, max_shift=3) == pytest.approx(
        skorokhod_j1_distance(g, f, max_shift=3), abs=1e-12
    )

    rng = np.random.default_rng(199108)
    n_cal, n_te = 160, 200

    def sample_jump_paths(n: int) -> tuple[np.ndarray, np.ndarray]:
        Y_pred = np.tile((t_grid >= 0.50).astype(float) * 2.5, (n, 1))
        shifts = rng.integers(-2, 3, size=n)
        Y_true = np.empty_like(Y_pred)
        for i in range(n):
            jump_idx = int(T // 2 + shifts[i])
            path = np.zeros(T)
            path[jump_idx:] = 2.5
            Y_true[i] = path + rng.normal(0.0, 0.08, size=T)
        return Y_true, Y_pred

    Yc_t, Yc_p = sample_jump_paths(n_cal)
    Yt_t, Yt_p = sample_jump_paths(n_te)
    lcp = LogunovSkorokhodCP(alpha=0.10, max_shift=3, time_weight=1.0).calibrate(Yc_t, Yc_p)
    assert lcp.quantile_ is not None
    cov = float(np.mean(lcp.is_covered(Yt_t, Yt_p)))
    assert 0.84 <= cov <= 0.97, f"Unexpected Skorokhod CP coverage: {cov:.4f}"

    q_linf = float(np.quantile(np.max(np.abs(Yc_t - Yc_p), axis=1), 0.905))
    assert lcp.quantile_ < q_linf / 4.0, (
        f"Expected >4x tightening over L_inf ({lcp.quantile_:.3f} vs {q_linf:.3f})"
    )


def test_logunov_edge_cases_and_validation() -> None:
    # Identical constant paths -> 0 distance
    assert skorokhod_j1_distance(np.ones(10), np.ones(10)) == 0.0
    # T = 2 minimal trajectory
    assert skorokhod_j1_distance(np.array([0.0, 1.0]), np.array([0.0, 1.5])) == pytest.approx(0.5)
    # max_shift > T clamps cleanly
    assert skorokhod_j1_distance(np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 2.0]), max_shift=99) == 0.0
    # n_cal = 1 -> inf threshold
    lcp1 = LogunovSkorokhodCP(alpha=0.10).calibrate(np.zeros((1, 5)), np.ones((1, 5)))
    assert lcp1.quantile_ is not None and math.isinf(lcp1.quantile_)
    assert bool(lcp1.is_covered(np.zeros((1, 5)), np.full((1, 5), 100.0))[0])

    # Params & reset
    assert lcp1.get_params()["max_shift"] == 3
    assert lcp1.set_params(max_shift=5).max_shift == 5
    assert lcp1.quantile_ is None

    # Fail closed on bad inputs
    with pytest.raises(ValueError):
        skorokhod_j1_distance(np.array([1.0]), np.array([1.0]))
    with pytest.raises(ValueError):
        skorokhod_j1_distance(np.array([1.0, 2.0]), np.array([1.0, np.nan]))
    with pytest.raises(ValueError):
        skorokhod_j1_distance(np.array([1.0, 2.0]), np.array([1.0, 2.0]), max_shift=-1)
    with pytest.raises(ValueError):
        skorokhod_j1_distance(np.array([1.0, 2.0]), np.array([1.0, 2.0]), time_weight=-0.5)
    with pytest.raises(RuntimeError):
        LogunovSkorokhodCP().is_covered(np.zeros((2, 4)), np.zeros((2, 4)))


def test_top_level_exports_and_pure_numpy_import() -> None:
    expected = (
        "ErmolievMeasureDRO",
        "ErmolievConformalSensitivity",
        "ErmolievSensitivityResult",
        "YurinskiiHilbertCP",
        "yurinskii_spectral_constant",
        "yurinskii_tail_probability",
        "yurinskii_tail_radius",
        "LogunovSkorokhodCP",
        "skorokhod_j1_distance",
    )
    for name in expected:
        assert name in pc.__all__
        assert hasattr(pc, name)
