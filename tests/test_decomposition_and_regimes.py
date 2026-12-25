"""Invariant tests for causal FX/basis decomposition, 3-layer regimes, Hawkes, and INGARCH."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.decomposition import DecompositionConfig, decompose_premium
from src.pipeline import load_dataset
from src.regimes import (
    RegimeConfig,
    _hawkes_nll_and_grad,
    _ingarch_nll_and_grad,
    build_regime_frame,
    detect_depeg_gate,
    estimate_hawkes_causal,
    estimate_ingarch_causal,
    fit_hawkes_bar_units,
    fit_ingarch,
)

FIXTURE_PARQUET = Path("data/fixtures/bybit_svb_depeg_2023_5m.parquet")


def _make_synthetic_closes(n: int = 300, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-06-01 00:05:00", periods=n, freq="5min", tz="UTC")
    # Common FX shock (+80 bps step at bar 150) + idiosyncratic BTC dislocation (+20 bps pulse at bar 60..80)
    fx_true = np.zeros(n, dtype=np.float64)
    fx_true[150:] = 0.0080
    btc_idio = np.zeros(n, dtype=np.float64)
    btc_idio[60:80] = 0.0020

    base_prices = {"BTC": 60_000.0, "ETH": 3_000.0, "SOL": 150.0, "BNB": 600.0}
    cols: dict[str, np.ndarray] = {}
    for asset, p0 in base_prices.items():
        rw = p0 * np.exp(np.cumsum(rng.normal(0.0, 0.0005, size=n)))
        spread = fx_true + (btc_idio if asset == "BTC" else 0.0) + rng.normal(0.0, 0.00005, size=n)
        cols[f"{asset}USDC_close"] = rw * np.exp(spread)
        cols[f"{asset}USDT_close"] = rw
    return pd.DataFrame(cols, index=idx)


def test_decompose_premium_causality_and_no_synthetic_usdc_fabrication() -> None:
    prices = _make_synthetic_closes(n=260)
    cfg = DecompositionConfig()

    full = decompose_premium(prices, cfg=cfg, bar_freq="5min")

    # Strict prefix invariance (zero look-ahead)
    cut = 130
    pref = decompose_premium(prices.iloc[:cut], cfg=cfg, bar_freq="5min")
    max_diff = float((full.iloc[:cut] - pref).abs().max().max())
    assert max_diff < 1e-11, f"Look-ahead leak in decompose_premium: {max_diff}"

    # Separates common FX shock from idiosyncratic BTC basis cleanly
    # During BTC-only pulse (bars 65..78): fx_hat stays near 0, basis_smooth captures ~+20 bps
    assert abs(float(full["fx_hat"].iloc[65:78].mean())) < 0.0003
    assert float(full["basis_smooth"].iloc[65:78].mean()) > 0.0012
    # During common FX shock (bars 160..220): fx_hat tracks +80 bps, basis_raw returns near 0
    assert float(full["fx_hat"].iloc[160:220].mean()) == pytest.approx(0.0080, abs=0.0004)
    assert abs(float(full["basis_raw"].iloc[160:220].mean())) < 0.0004

    # Must FAIL cleanly if USDC columns are missing (NEVER silently synthesize USDC = USDT!)
    usdt_only = prices[[c for c in prices.columns if "USDC" not in c]]
    with pytest.raises((KeyError, ValueError)):
        decompose_premium(usdt_only, cfg=cfg, bar_freq="5min")


def test_decompose_and_regimes_svb_fixture_causality_and_depeg_trigger() -> None:
    ds = load_dataset(FIXTURE_PARQUET)
    prices = ds["prices"]

    decomp_full = decompose_premium(prices, cfg=DecompositionConfig(), bar_freq="5min")
    reg_cfg = RegimeConfig(enable_ingarch=True, enable_hawkes=True)
    reg_full = build_regime_frame(decomp_full, cfg=reg_cfg, bar_freq="5min")

    # Strict causal prefix invariance across decomposition + 3-layer regimes
    cut = 432  # mid-crash (1.5 days in)
    decomp_pref = decompose_premium(prices.iloc[:cut], cfg=DecompositionConfig(), bar_freq="5min")
    reg_pref = build_regime_frame(decomp_pref, cfg=reg_cfg, bar_freq="5min")

    num_cols = [c for c in reg_full.columns if pd.api.types.is_numeric_dtype(reg_full[c])]
    for col in num_cols:
        a = reg_full[col].iloc[:cut].to_numpy(dtype=float)
        b = reg_pref[col].to_numpy(dtype=float)
        np.testing.assert_allclose(a, b, rtol=0.0, atol=1e-11, equal_nan=True)
    assert (reg_full["regime"].iloc[:cut].values == reg_pref["regime"].values).all()

    # SVB crash MUST trip Layer 1 depeg gate during peak depeg bars
    assert int(reg_full["depeg_flag"].sum()) > 200
    peak_ts = decomp_full["p_raw"].idxmax()
    assert bool(reg_full.loc[peak_ts, "depeg_flag"]) is True
    assert reg_full.loc[peak_ts, "regime"] == "depeg"
    # Pre-depeg calm morning (Mar 10 early) should NOT be flagged as depeg
    assert bool(reg_full["depeg_flag"].iloc[:50].any()) is False


def test_detect_depeg_gate_hysteresis_and_severe_shock() -> None:
    idx = pd.date_range("2024-01-01 00:05:00", periods=40, freq="5min", tz="UTC")
    fx = np.zeros(40, dtype=np.float64)
    # Single severe shock of 120 bps at bar 10 immediately trips gate and holds during 15m (3-bar) cooldown
    fx[10] = 0.0120
    gate = detect_depeg_gate(
        pd.Series(fx, index=idx),
        bar_minutes=5.0,
        depeg_delta_bps=50.0,
        depeg_severe_bps=100.0,
        depeg_min_minutes=10.0,
        depeg_recover_bps=25.0,
        depeg_cooldown_minutes=15.0,
    )
    assert bool(gate["depeg_flag"].iloc[9]) is False
    assert bool(gate["depeg_flag"].iloc[10]) is True
    assert gate["depeg_reason"].iloc[10] == "severe_fx_shock"
    # Cooldown lasts 3 consecutive calm bars (11, 12, 13 -> clears on bar 13)
    assert bool(gate["depeg_flag"].iloc[11]) is True
    assert bool(gate["depeg_flag"].iloc[12]) is True
    assert bool(gate["depeg_flag"].iloc[13]) is False


def test_hawkes_gradient_fit_and_causality() -> None:
    # 1. Exact analytic gradient vs central finite differences
    rng = np.random.default_rng(123)
    times = np.sort(rng.uniform(0.5, 199.5, size=45))
    theta = np.array([-2.2, -0.7, 0.3], dtype=np.float64)
    _, analytic_grad = _hawkes_nll_and_grad(theta, times, horizon=200.0, stability_epsilon=0.02)

    eps = 1e-6
    fd_grad = np.zeros(3, dtype=np.float64)
    for j in range(3):
        tp = theta.copy()
        tm = theta.copy()
        tp[j] += eps
        tm[j] -= eps
        fp, _ = _hawkes_nll_and_grad(tp, times, horizon=200.0, stability_epsilon=0.02)
        fm, _ = _hawkes_nll_and_grad(tm, times, horizon=200.0, stability_epsilon=0.02)
        fd_grad[j] = (fp - fm) / (2.0 * eps)
    np.testing.assert_allclose(analytic_grad, fd_grad, rtol=1e-5, atol=1e-6)

    # 2. Maximum likelihood on Ogata-thinning simulated clustered Hawkes events (true n = 0.55)
    mu_true, alpha_true, beta_true = 0.04, 0.275, 0.50  # n = 0.55
    horizon = 2500.0
    sim_times: list[float] = []
    t_cur = 0.0
    while t_cur < horizon:
        # Upper bound intensity immediately after previous timestamp
        lam_ub = mu_true + sum(alpha_true * np.exp(-beta_true * (t_cur - tj)) for tj in sim_times[-30:])
        u = rng.uniform()
        t_cur += -np.log(max(u, 1e-12)) / max(lam_ub, 1e-8)
        if t_cur >= horizon:
            break
        lam_now = mu_true + sum(alpha_true * np.exp(-beta_true * (t_cur - tj)) for tj in sim_times[-30:])
        if rng.uniform() * lam_ub <= lam_now:
            sim_times.append(t_cur)

    def nll(mu: float, alpha: float, beta: float) -> float:
        share = alpha / beta / 0.98
        point = np.log([mu, beta, share / (1.0 - share)])
        return _hawkes_nll_and_grad(point, np.asarray(sim_times), horizon=horizon, stability_epsilon=0.02)[0]

    fitted = fit_hawkes_bar_units(np.asarray(sim_times), horizon, stability_epsilon=0.02)
    assert fitted is not None
    assert nll(fitted.mu, fitted.alpha, fitted.beta) < nll(mu_true, alpha_true, beta_true)

    # 3. Causal rolling estimation prefix invariance
    idx = pd.date_range("2024-01-01 00:05:00", periods=400, freq="5min", tz="UTC")
    ev = pd.Series(False, index=idx)
    ev.iloc[[15, 16, 17, 40, 41, 60, 80, 81, 82, 110, 140, 141, 180, 210, 211, 250, 280, 320, 321, 322]] = True

    h_full = estimate_hawkes_causal(ev, bar_minutes=5.0, warmup_hours=4.0, window_hours=12.0, refit_hours=2.0, min_events=5)
    h_pref = estimate_hawkes_causal(ev.iloc[:220], bar_minutes=5.0, warmup_hours=4.0, window_hours=12.0, refit_hours=2.0, min_events=5)

    valid_n = h_full["hawkes_n"].dropna()
    assert not valid_n.empty
    for col in ("hawkes_n", "hawkes_lambda", "hawkes_mu", "hawkes_alpha", "hawkes_beta"):
        np.testing.assert_allclose(
            h_full[col].iloc[:220].to_numpy(dtype=float),
            h_pref[col].to_numpy(dtype=float),
            atol=1e-12,
            equal_nan=True,
        )


def test_ingarch_gradient_fit_and_causality() -> None:
    rng = np.random.default_rng(456)
    y = rng.binomial(1, 0.12, size=250).astype(np.float64)
    # Inject clustered bursts
    y[50:56] = 1.0
    y[120:125] = 1.0

    # 1. Exact analytic gradient vs central finite differences
    theta = np.array([-2.5, 0.4, -0.3], dtype=np.float64)
    _, analytic_grad = _ingarch_nll_and_grad(theta, y)
    eps = 1e-6
    fd_grad = np.zeros(3, dtype=np.float64)
    for j in range(3):
        tp = theta.copy()
        tm = theta.copy()
        tp[j] += eps
        tm[j] -= eps
        fp, _ = _ingarch_nll_and_grad(tp, y)
        fm, _ = _ingarch_nll_and_grad(tm, y)
        fd_grad[j] = (fp - fm) / (2.0 * eps)
    np.testing.assert_allclose(analytic_grad, fd_grad, rtol=1e-5, atol=1e-6)

    # 2. Maximum likelihood on simulated clustered counts
    omega_true, alpha_true, beta_true = 0.03, 0.30, 0.50
    sim = np.zeros(3000)
    lam = omega_true / (1.0 - alpha_true - beta_true)
    for t in range(1, sim.size):
        lam = omega_true + alpha_true * sim[t - 1] + beta_true * lam
        sim[t] = rng.poisson(lam)

    def nll(omega: float, alpha: float, beta: float) -> float:
        total = (alpha + beta) / 0.98
        return _ingarch_nll_and_grad(np.log([omega, total / (1.0 - total), alpha / beta]), sim)[0]

    params = fit_ingarch(sim)
    assert params is not None
    assert nll(params.omega, params.alpha, params.beta) < nll(omega_true, alpha_true, beta_true)

    # 3. Causal rolling prefix invariance
    idx = pd.date_range("2024-01-01 00:05:00", periods=300, freq="5min", tz="UTC")
    ev = pd.Series(y[:250].tolist() + [0.0] * 50, index=idx).astype(bool)
    ig_full = estimate_ingarch_causal(ev, bar_minutes=5.0, window_hours=8.0, refit_hours=2.0, min_events=5)
    ig_pref = estimate_ingarch_causal(ev.iloc[:180], bar_minutes=5.0, window_hours=8.0, refit_hours=2.0, min_events=5)

    for col in ("ingarch_n", "ingarch_lambda"):
        np.testing.assert_allclose(
            ig_full[col].iloc[:180].to_numpy(dtype=float),
            ig_pref[col].to_numpy(dtype=float),
            atol=1e-12,
            equal_nan=True,
        )


def test_mean_shift_alarm_holds_stress_until_it_clears() -> None:
    """A persistent mean shift trips only the mean CUSUM. The gate must not flip on every other bar."""
    n = 500
    idx = pd.date_range("2024-01-01 00:05:00", periods=n, freq="5min", tz="UTC")
    rng = np.random.default_rng(1)
    z = np.concatenate([rng.normal(0.0, 0.3, size=200), np.full(200, 0.9), np.full(100, -0.9)])
    frame = pd.DataFrame(
        {"fx_xsec": 0.0, "basis_raw": np.cumsum(rng.normal(0.0, 1e-5, size=n)), "z_innov": z, "fx_z_innov": 0.0},
        index=idx,
    )
    cfg = RegimeConfig(enable_ingarch=False, enable_hawkes=False)
    regime = build_regime_frame(frame, cfg=cfg, bar_freq="5min")

    alarm = regime["cusum_mean"] >= cfg.cusum_mean_h
    assert int(alarm.sum()) > 100
    assert regime.loc[alarm, "stress_flag"].all()
    # The alarm must still release once the statistic falls back below its threshold.
    assert not regime.loc[~alarm, "stress_flag"].any()
