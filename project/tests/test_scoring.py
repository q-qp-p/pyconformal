"""Unit & property tests for pyconformal.scoring (Pillar 2 / Pillar 3 core)."""
from __future__ import annotations

import numpy as np
import pytest

from pyconformal import scoring
from pyconformal.scoring import (
    DistributionalFMConformalizer,
    ScoreGuidedConformal,
    beta_energy_score,
    crls_grid,
    crps_empirical,
    crps_grid,
    dpd_score,
    fold_amce,
    log_score_density,
    mcb_dsc_decomposition,
    pit_diagnostics,
    weighted_interval_score,
    wis,
    worst_slab_coverage,
)


def test_crps_empirical_matches_naive_and_beta1():
    rng = np.random.default_rng(7)
    samples = rng.normal(loc=1.5, scale=0.8, size=(40, 25))
    y = rng.normal(loc=1.5, scale=0.8, size=40)
    fast = crps_empirical(samples, y, return_per_sample=True)
    # Naive O(M^2) reference
    ref = np.array([
        np.mean(np.abs(samples[i] - y[i]))
        - 0.5 * np.mean(np.abs(samples[i, :, None] - samples[i, None, :]))
        for i in range(40)
    ])
    np.testing.assert_allclose(fast, ref, rtol=1e-12, atol=1e-12)
    assert np.isclose(beta_energy_score(samples, y, beta=1.0), crps_empirical(samples, y), atol=1e-12)


def test_beta_energy_score_strict_propriety_and_validation():
    rng = np.random.default_rng(11)
    y = rng.normal(0.0, 1.0, size=300)
    good = rng.normal(0.0, 1.0, size=(300, 40))
    bad = rng.normal(1.2, 1.5, size=(300, 40))
    for beta in (0.5, 1.0, 1.5):
        assert beta_energy_score(good, y, beta=beta) < beta_energy_score(bad, y, beta=beta)
    with pytest.raises(ValueError):
        beta_energy_score(good, y, beta=0.0)
    with pytest.raises(ValueError):
        beta_energy_score(good, y, beta=2.0)


def test_density_scores_crls_and_dpd():
    grid = np.linspace(-6.0, 6.0, 401)
    y = np.linspace(-1.5, 1.5, 30)
    # Standard normal PDF and CDF
    pdf = np.exp(-0.5 * grid[None, :] ** 2) / np.sqrt(2.0 * np.pi)
    pdf = np.repeat(pdf, len(y), axis=0)
    cdf = np.cumsum(pdf, axis=1) * (grid[1] - grid[0])
    cdf = np.clip(cdf, 1e-9, 1.0 - 1e-9)

    nll_dpd = dpd_score(grid, pdf, y, alpha=0.0)
    nll_direct = log_score_density(np.exp(-0.5 * y**2) / np.sqrt(2.0 * np.pi))
    assert abs(nll_dpd - nll_direct) < 1e-3

    cde = dpd_score(grid, pdf, y, alpha=1.0)
    assert np.isfinite(cde)
    crls = crls_grid(cdf, grid, y)
    assert crls > 0.0 and np.isfinite(crls)


@pytest.mark.parametrize("metric", ["brier", "crps", "wis"])
def test_mcb_dsc_exact_identity(metric):
    rng = np.random.default_rng(42)
    n = 120
    if metric == "brier":
        p = rng.uniform(0.05, 0.95, size=n)
        y = (rng.uniform(size=n) < p).astype(float)
        res = mcb_dsc_decomposition(p, y, metric="brier")
    else:
        taus = np.array([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
        x = rng.normal(size=n)
        y = 1.5 * x + rng.normal(scale=0.7, size=n)
        offsets = np.array([-1.64, -1.28, -0.67, 0.0, 0.67, 1.28, 1.64])
        q_grid = 1.2 * x[:, None] + 0.5 * offsets[None, :]
        res = mcb_dsc_decomposition(q_grid, y, metric=metric, taus=taus)

    assert res["check_identity_err"] < 1e-12
    assert abs(res["total"] - (res["uncertainty"] + res["mcb"] - res["dsc"])) < 1e-12
    assert res["mcb"] >= -1e-12
    assert res["dsc"] >= -1e-12


def test_fold_amce_prevents_sign_cancellation():
    # Fold 0 overcovers by +10pp, Fold 1 undercovers by -10pp -> pooled error 0, AMCE 0.10!
    y_folds = [np.zeros(100), np.zeros(100)]
    lo0 = np.full((100, 1), -1.0)
    hi0 = np.full((100, 1), 1.0)
    lo0[:10] = 2.0  # 90% cov (target 80% -> +0.10)
    lo1 = np.full((100, 1), -1.0)
    hi1 = np.full((100, 1), 1.0)
    lo1[:30] = 2.0  # 70% cov (target 80% -> -0.10)
    out = fold_amce(y_folds, [lo0, lo1], [hi0, hi1], nominal_levels=(0.80,))
    assert abs(out["per_level_cov"]["0.80"] - 0.80) < 1e-12
    assert abs(out["amce"] - 0.10) < 1e-12


def test_edge_cases_n1_constant_y_ties_and_nan_fail_closed():
    # n = 1 & constant y
    y1 = np.array([3.0])
    s1 = np.array([[2.0, 3.0, 4.0]])
    assert np.isfinite(crps_empirical(s1, y1))
    assert np.isfinite(beta_energy_score(s1, y1, beta=0.5))

    y_const = np.full(20, 5.0)
    taus = np.array([0.1, 0.5, 0.9])
    q_tied = np.full((20, 3), 5.0)
    assert crps_grid(q_tied, taus, y_const) == 0.0
    assert wis(q_tied[:, :1], q_tied[:, 2:], q_tied[:, 1], [0.2], y_const) == 0.0
    dec = mcb_dsc_decomposition(q_tied, y_const, metric="crps", taus=taus)
    assert dec["check_identity_err"] < 1e-12

    # NaN / Inf fail-closed
    with pytest.raises(ValueError):
        crps_empirical(np.array([[1.0, np.nan]]), np.array([1.0]))
    with pytest.raises(ValueError):
        log_score_density(np.array([0.5, np.inf]))


def test_worst_slab_and_pit_diagnostics_deterministic():
    rng = np.random.default_rng(123)
    X = rng.normal(size=(200, 4))
    y = rng.normal(size=200)
    lo = np.full(200, -1.645)
    hi = np.full(200, 1.645)
    w1 = worst_slab_coverage(X, y, lo, hi, n_slabs=200, delta=0.15, random_state=42)
    w2 = worst_slab_coverage(X, y, lo, hi, n_slabs=200, delta=0.15, random_state=42)
    assert w1 == w2
    assert 0.0 <= w1 <= 1.0
    pit = pit_diagnostics(rng.uniform(size=500))
    assert pit["pit_ks"] < 0.15 and pit["pit_wasserstein1"] < 0.05


def test_score_guided_conformal_and_bimodal_dcp():
    rng = np.random.default_rng(2026)
    taus = np.array([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
    # Bimodal R !_|_ X: for x > 0, Y ~ 0.5 N(-3, 0.35^2) + 0.5 N(+3, 0.35^2); for x <= 0, Y ~ N(0, 0.4^2)
    n_cal, n_test = 600, 600
    x_cal = rng.uniform(-1, 1, size=n_cal)
    x_test = rng.uniform(-1, 1, size=n_test)

    def sample_bimodal(x_vec):
        signs = rng.choice([-1.0, 1.0], size=len(x_vec))
        y_bi = signs * 3.0 + rng.normal(0.0, 0.35, size=len(x_vec))
        y_uni = rng.normal(0.0, 0.40, size=len(x_vec))
        return np.where(x_vec > 0.0, y_bi, y_uni)

    y_cal = sample_bimodal(x_cal)
    y_test = sample_bimodal(x_test)

    # Bar distribution representing an FM that captures bimodality (slightly overconfident)
    borders = np.linspace(-6.0, 6.0, 241)
    mids = 0.5 * (borders[:-1] + borders[1:])

    def fm_bar_probs(x_vec):
        probs = np.empty((len(x_vec), len(mids)), dtype=np.float64)
        for i, xv in enumerate(x_vec):
            if xv > 0.0:
                p = 0.5 * np.exp(-0.5 * ((mids + 3.0) / 0.28) ** 2) + 0.5 * np.exp(-0.5 * ((mids - 3.0) / 0.28) ** 2)
            else:
                p = np.exp(-0.5 * (mids / 0.30) ** 2)
            p = p + 1e-6
            probs[i] = p / np.sum(p)
        return probs

    p_cal = fm_bar_probs(x_cal)
    p_test = fm_bar_probs(x_test)

    # DCP preserves BOTH modes (disconnected prediction set!) on x_test > 0 with shorter length than unimodal interval
    dcp = DistributionalFMConformalizer(mode="dcp", taus=taus)
    dcp.fit(y_cal, borders=borders, probs_cal=p_cal)
    mask, lengths = dcp.predict_dcp_sets_bar(borders, p_test, alpha=0.10)
    # Check coverage on test
    bin_idx = np.clip(np.searchsorted(borders, y_test) - 1, 0, len(mids) - 1)
    cov_dcp = float(np.mean(mask[np.arange(n_test), bin_idx]))
    assert 0.85 <= cov_dcp <= 0.96
    # Check bimodality preserved: for x_test > 0, central gap around y = 0 is EXCLUDED from the HDR set!
    mid_bin = int(np.argmin(np.abs(mids)))
    bi_idx = x_test > 0.0
    assert float(np.mean(~mask[bi_idx, mid_bin])) > 0.95
    assert float(np.mean(lengths[bi_idx])) < 3.5  # unimodal 90% interval spans > 6.5!

    # Repeated fit() idempotency & ScoreGuidedConformal OOF
    q_cal = DistributionalFMConformalizer.quantiles_from_bar_probs(borders, p_cal, taus)
    q_test = DistributionalFMConformalizer.quantiles_from_bar_probs(borders, p_test, taus)
    sgc = ScoreGuidedConformal(taus=taus, objective="crps")
    sgc.fit(q_cal[300:], y_cal[300:], q_tune=q_cal[:300], y_tune=y_cal[:300])
    pred1 = sgc.predict(q_test)
    sgc.fit(q_cal[300:], y_cal[300:], q_tune=q_cal[:300], y_tune=y_cal[:300])
    pred2 = sgc.predict(q_test)
    np.testing.assert_allclose(pred1, pred2, atol=1e-12)
    # Non-crossing guaranteed
    assert np.all(np.diff(pred1, axis=1) >= -1e-12)
    cov90 = float(np.mean((y_test >= pred1[:, 0]) & (y_test <= pred1[:, -1])))
    assert 0.86 <= cov90 <= 0.95
