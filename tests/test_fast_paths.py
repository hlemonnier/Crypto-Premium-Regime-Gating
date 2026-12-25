"""Pin the vectorized and list-based hot paths to plain bar-by-bar reference loops on random data with gaps."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.backtest import (
    BacktestConfig,
    build_trade_log,
    extract_completed_trades,
    run_tradeable_backtest,
)
from src.decomposition import _kalman_fuse_fx
from src.execution_model import _causal_bar_adv_usd
from src.regimes import (
    RegimeConfig,
    _ingarch_nll_and_grad,
    _online_markov_stress_filter,
    build_regime_frame,
)
from src.stats import newey_west_lrv_ratio, stationary_block_bootstrap_deltas
from src.strategy import (
    StrategyConfig,
    build_strategy_signals,
    estimate_causal_ou_params,
)


def _index(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2024-01-01 00:05:00", periods=n, freq="5min", tz="UTC")


def _with_gaps(x: np.ndarray, rng: np.random.Generator, share: float = 0.08) -> np.ndarray:
    return np.where(rng.random(x.shape) < share, np.nan, x)


@pytest.mark.parametrize("use_spot", [True, False])
def test_fx_fusion_matches_bar_by_bar_kalman_filter(use_spot: bool) -> None:
    rng = np.random.default_rng(11)
    n = 600
    level = np.cumsum(rng.normal(0.0, 2e-5, size=n)) + np.where(np.arange(n) > 300, 0.01, 0.0)
    proxies = _with_gaps(level[:, None] + rng.normal(0.0, 1e-4, size=(n, 3)), rng, share=0.35)
    proxies[:4] = np.nan
    proxies[50, 1] = np.inf
    spot = _with_gaps(level + rng.normal(0.0, 5e-5, size=n), rng, share=0.5)
    q, r_proxy, r_spot, adapt_z, floor = 1e-10, 2.5e-8, 4e-9, 3.0, 1e-5

    expected = np.full((n, 4), np.nan)
    x = p = math.nan
    for t in range(n):
        sensors = []
        seen = proxies[t][np.isfinite(proxies[t])]
        if seen.size:
            sensors.append((float(np.median(seen)), r_proxy / seen.size))
        if use_spot and np.isfinite(spot[t]):
            sensors.append((float(spot[t]), r_spot))
        r = 1.0 / sum(1.0 / var for _, var in sensors) if sensors else math.nan
        y = r * sum(value / var for value, var in sensors) if sensors else math.nan
        if math.isnan(x):
            if sensors:
                x, p = y, r
                expected[t] = x, y, p, 0.0
            continue
        predicted, prior = x, p + q
        z = math.nan
        if sensors:
            v = y - predicted
            z = v / math.sqrt(max(prior + r, floor**2))
            if z * z > adapt_z**2:
                prior = p + max(q, v * v - r)
            gain = prior / max(prior + r, floor**2)
            x, p = predicted + gain * v, max((1.0 - gain) * prior, 1e-16)
        else:
            p = prior
        expected[t] = x, predicted, p, z

    got = _kalman_fuse_fx(
        proxies, spot, use_spot=use_spot, q_base=q, r_proxy=r_proxy, r_spot=r_spot, adapt_z=adapt_z, sigma_floor=floor
    )
    np.testing.assert_allclose(np.column_stack(got), expected, rtol=1e-9, atol=1e-15)


def test_ingarch_likelihood_matches_bar_by_bar_recursion() -> None:
    rng = np.random.default_rng(12)
    for _ in range(20):
        y = rng.poisson(rng.uniform(0.02, 0.5), size=300).astype(np.float64)
        theta = rng.uniform([-6.0, -3.0, -3.0], [0.0, 3.0, 3.0])
        omega = math.exp(theta[0])
        s1, s2 = 1.0 / (1.0 + np.exp(-theta[1:]))
        alpha, beta = 0.98 * s1 * s2, 0.98 * s1 * (1.0 - s2)

        lam = omega / (1.0 - 0.98 * s1)
        d_lam = np.array([1.0, lam, lam]) / (1.0 - 0.98 * s1)
        nll = 0.0
        grad = np.zeros(3)
        for t in range(1, y.size):
            d_lam = np.array([1.0, y[t - 1], lam]) + beta * d_lam
            lam = omega + alpha * y[t - 1] + beta * lam
            nll += lam - y[t] * math.log(lam)
            grad += (1.0 - y[t] / lam) * d_lam
        expected_grad = [
            grad[0] * omega,
            (grad[1] * s2 + grad[2] * (1.0 - s2)) * 0.98 * s1 * (1.0 - s1),
            (grad[1] - grad[2]) * 0.98 * s1 * s2 * (1.0 - s2),
        ]

        got_nll, got_grad = _ingarch_nll_and_grad(theta, y)
        assert got_nll == pytest.approx(nll, rel=1e-12)
        np.testing.assert_allclose(got_grad, expected_grad, rtol=1e-9)


def test_stress_state_matches_bar_by_bar_filter_and_hysteresis() -> None:
    rng = np.random.default_rng(13)
    n = 1500
    burst = np.where((np.arange(n) // 100) % 3 == 1, 3.0, 0.8)
    z_basis = _with_gaps(rng.normal(size=n) * burst, rng)
    z_fx = _with_gaps(rng.normal(size=n), rng, share=0.3)
    cfg = RegimeConfig(enable_ingarch=False, enable_hawkes=False)

    p00, p11, var = cfg.markov_p00, cfg.markov_p11, cfg.markov_stress_vol_mult**2
    pi = (1.0 - p00) / (2.0 - p00 - p11)
    expected_prob = []
    for t in range(n):
        weight_calm, weight_stress = (1.0 - pi) * p00 + pi * (1.0 - p11), (1.0 - pi) * (1.0 - p00) + pi * p11
        for z in (z_basis[t], z_fx[t]):
            if np.isfinite(z):
                zc = min(max(z, -6.0), 6.0)
                weight_calm *= math.exp(-0.5 * zc * zc)
                weight_stress *= math.exp(-0.5 * zc * zc / var) / math.sqrt(var)
        pi = weight_stress / (weight_calm + weight_stress)
        expected_prob.append(pi)
    prob = _online_markov_stress_filter(z_basis, z_fx, p00=p00, p11=p11, stress_vol_mult=cfg.markov_stress_vol_mult)
    np.testing.assert_allclose(prob, expected_prob, rtol=1e-9)

    fx = np.where((np.arange(n) > 700) & (np.arange(n) < 740), 0.012, 0.0)
    basis = np.cumsum(rng.normal(size=n) * burst) * 1e-5
    frame = pd.DataFrame({"fx_xsec": fx, "basis_raw": basis, "z_innov": z_basis, "fx_z_innov": z_fx}, index=_index(n))
    reg = build_regime_frame(frame, cfg=cfg, bar_freq="5min")
    in_stress = False
    expected_regime = []
    for row in reg.itertuples():
        if row.depeg_flag:
            in_stress = True
        elif not in_stress:
            in_stress = (
                row.stress_prob >= cfg.markov_enter_prob
                or row.vol_ratio >= cfg.vol_ratio_enter
                or row.cusum_var >= cfg.cusum_var_h
                or row.cusum_mean >= cfg.cusum_mean_h
            )
        else:
            in_stress = not (
                row.stress_prob <= cfg.markov_exit_prob
                and row.vol_ratio <= cfg.vol_ratio_exit
                and row.cusum_var < cfg.cusum_var_h
                and row.cusum_mean < cfg.cusum_mean_h
            )
        expected_regime.append("depeg" if row.depeg_flag else "stress" if in_stress else "calm")
    assert set(expected_regime) == {"calm", "stress", "depeg"}
    assert reg["regime"].tolist() == expected_regime
    assert reg["stress_flag"].tolist() == [r != "calm" for r in expected_regime]


def test_strategy_signals_match_bar_by_bar_policy_with_and_without_shared_ou_estimates() -> None:
    rng = np.random.default_rng(14)
    n = 3000
    idx = _index(n)
    noise = rng.normal(size=(2, n))
    basis, fx = np.zeros(n), np.zeros(n)
    for t in range(1, n):
        basis[t] = 0.97 * basis[t - 1] + 4e-4 * noise[0, t]
        fx[t] = 0.995 * fx[t - 1] + 1e-4 * noise[1, t]
    basis[:200] = rng.normal(0.0, 1e-3, size=200)  # white noise at first, so phi starts near zero
    decomp = pd.DataFrame(
        {
            "basis_smooth": _with_gaps(basis, rng, share=0.02),
            "fx_hat": _with_gaps(fx, rng, share=0.02),
            "basis_vol": _with_gaps(np.full(n, 3e-4), rng),
        },
        index=idx,
    )
    flags = {name: rng.random(n) < p for name, p in (("stress_flag", 0.2), ("self_exciting_widen", 0.1))}
    flags |= {name: rng.random(n) < 0.005 for name in ("depeg_flag", "self_exciting_riskoff")}
    regimes = pd.DataFrame(flags, index=idx)
    cost = pd.Series(_with_gaps(rng.uniform(0.5, 2.0, size=n), rng), index=idx)
    funding = pd.Series(rng.normal(0.0, 5e-5, size=n), index=idx)
    cfg = StrategyConfig(
        ou_window_hours=12.0, rebalance_deadband=0.1, max_holding_hours=4.0, stress_max_size=0.6, use_self_exciting_gate=True
    )

    ou = {}
    for name in ("basis_smooth", "fx_hat"):
        ou[name] = estimate_causal_ou_params(decomp[name], bar_minutes=5.0, cfg=cfg)
        want_horizon, want_reversion = [], []
        for phi in ou[name]["ou_phi"]:
            if math.isnan(phi):
                horizon, reversion = 576, 0.75
            elif phi <= cfg.ou_phi_min:
                horizon, reversion = 12, 0.0
            elif phi >= cfg.ou_phi_max:
                horizon, reversion = 864, min(1.0 - min(phi, 1.0) ** 864, 0.90)
            else:
                horizon = min(max(round(2.0 * math.log(0.5) / math.log(phi)), 12), 864)
                reversion = min(1.0 - phi**horizon, 0.90)
            want_horizon.append(horizon)
            want_reversion.append(reversion)
        assert ou[name]["horizon_bars"].tolist() == want_horizon
        np.testing.assert_allclose(ou[name]["reversion_fraction"], want_reversion, rtol=1e-12)
    assert (ou["basis_smooth"]["ou_phi"] <= cfg.ou_phi_min).any()
    assert (ou["fx_hat"]["ou_phi"] >= 1.0).any()

    pay = cost.ffill().fillna(2.5)
    position, held = 0.0, 0
    want_position, want_action = [], []
    for t in range(n):
        depeg = regimes["depeg_flag"].iloc[t]
        shocks = int(regimes["stress_flag"].iloc[t]) + int(regimes["self_exciting_widen"].iloc[t])
        cap = 1.0
        if regimes["stress_flag"].iloc[t]:
            cap = min(cap, cfg.stress_max_size)
        if regimes["self_exciting_widen"].iloc[t]:
            cap = min(cap, cfg.self_exciting_max_size)
        hurdle = cfg.entry_cost_multiplier * cfg.stress_entry_multiplier**shocks * 2.0 * pay.iloc[t] + cfg.edge_buffer_bps
        b, f = ou["basis_smooth"].iloc[t], ou["fx_hat"].iloc[t]
        horizon = b["horizon_bars"] if depeg else max(b["horizon_bars"], f["horizon_bars"])
        fx_edge = 0.0 if depeg else decomp["fx_hat"].iloc[t] * f["reversion_fraction"]
        reversion = decomp["basis_smooth"].iloc[t] * b["reversion_fraction"] + fx_edge
        edge = (reversion + horizon / 96.0 * funding.iloc[t]) * 1e4
        edge = edge if math.isfinite(edge) else 0.0
        phi = b["ou_phi"] if math.isnan(f["ou_phi"]) else f["ou_phi"]
        if 0.05 < phi < 0.998:
            scale = math.sqrt(max((1.0 - phi ** (2.0 * horizon)) / max(1.0 - phi * phi, 1e-4), 1.0))
        else:
            scale = min(math.sqrt(horizon), 6.0)
        vol = decomp["basis_vol"].iloc[t] * 1e4
        sigma = max(min(scale, 8.0) * max(1.0 if math.isnan(vol) else vol, 0.5), 2.0)
        size = min(max(edge / sigma, -cap), cap)

        side = math.copysign(1.0, position)
        qualifies = abs(edge) > hurdle and abs(size) >= cfg.min_trade_size
        if held >= 48 and qualifies and side * edge > 0.0:
            held = 0
        if depeg or regimes["self_exciting_riskoff"].iloc[t]:
            position, act = 0.0, "Risk-Off"
        elif position == 0.0:
            act = "Enter" if qualifies else "Flat"
            position, held = (size, 1) if act == "Enter" else (0.0, 0)
        elif held >= 48 or side * edge <= 0.0:
            position, act = 0.0, "Flat"
        else:
            if shocks == 0 and side * size >= abs(position) + cfg.rebalance_deadband and side * edge > hurdle:
                position = size
            held, act = held + 1, "Hold"
        want_position.append(position)
        want_action.append(act)
    assert set(want_action) == {"Enter", "Hold", "Flat", "Risk-Off"}

    kwargs: dict[str, Any] = {"one_way_cost_bps": cost, "funding_diff_8h": funding, "bar_freq": "5min", "cfg": cfg}
    sig = build_strategy_signals(decomp, regimes, **kwargs)
    assert sig["action"].tolist() == want_action
    np.testing.assert_allclose(sig["target_position"], want_position, rtol=1e-9)
    shared = build_strategy_signals(decomp, regimes, **kwargs, ou_basis=ou["basis_smooth"], ou_fx=ou["fx_hat"])
    pd.testing.assert_frame_equal(shared, sig, check_exact=True)


def test_trade_ledger_matches_sums_over_each_position_run() -> None:
    rng = np.random.default_rng(15)
    n = 400
    idx = _index(n)
    pos = np.repeat(rng.choice([-1.0, -0.5, 0.0, 0.5, 1.0], size=n // 4), 4)
    gross, fund, cost = rng.normal(0.0, 1e-3, size=(3, n))
    cost = np.abs(cost)
    net = gross + fund - cost
    ledger = extract_completed_trades(*(pd.Series(x, index=idx) for x in (pos, net, gross, fund, cost)))

    sign = np.sign(pos)
    starts = [t for t in range(n) if sign[t] != 0.0 and (t == 0 or sign[t] != sign[t - 1])]
    assert len(ledger) == len(starts)
    for trade, start in zip(ledger.itertuples(), starts, strict=True):
        end = next((t for t in range(start, n) if sign[t] != sign[start]), n - 1)
        # A flip bar belongs to the closing trade, and its cost is split by the size of each side
        opened_by_flip = start > 0 and sign[start - 1] != 0.0
        closed_by_flip = sign[end] == -sign[start]
        entry_share = abs(pos[start]) / (abs(pos[start]) + abs(pos[start - 1])) if opened_by_flip else 1.0
        exit_share = abs(pos[end - 1]) / (abs(pos[end - 1]) + abs(pos[end])) if closed_by_flip else 1.0
        own = slice(start + 1 if opened_by_flip else start, end + 1)
        paid = cost[start : end + 1].copy()
        paid[0] *= entry_share
        paid[-1] *= exit_share
        assert trade.entry_time == idx[start] and trade.exit_time == idx[end]
        assert trade.side == ("ShortPremium" if sign[start] > 0.0 else "LongPremium")
        assert trade.holding_bars == end - start
        assert trade.costs == pytest.approx(paid.sum(), rel=1e-12)
        assert trade.gross_pnl == pytest.approx(gross[own].sum(), abs=1e-15)
        assert trade.net_pnl == pytest.approx(gross[own].sum() + fund[own].sum() - paid.sum(), abs=1e-15)


def test_trade_log_without_metrics_is_the_log_of_the_full_backtest() -> None:
    rng = np.random.default_rng(16)
    n = 500
    idx = _index(n)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 1e-3, size=(n, 2)), axis=0))
    prices = pd.DataFrame(_with_gaps(close, rng, share=0.03), index=idx, columns=["BTCUSDC_close", "BTCUSDT_close"])
    target = pd.Series(np.repeat(rng.choice([-1.0, 0.0, 1.0], size=n // 10), 10), index=idx)
    funding = pd.DataFrame({"BTCUSDC_funding": 2e-4, "BTCUSDT_funding": 1e-4}, index=idx[95::96])
    rate = pd.Series(1.0 + rng.normal(0.0, 1e-4, size=n), index=idx)
    kwargs: dict[str, Any] = {"usdc_usdt_rate": rate, "cfg": BacktestConfig(), "bar_freq": "5min"}

    full_log, _, _ = run_tradeable_backtest(prices, target, funding=funding, **kwargs)
    log = build_trade_log(prices, target, funding=funding, **kwargs)
    pd.testing.assert_frame_equal(log, full_log, check_exact=True)
    # Settlements already aligned to the bars give the same account
    aligned = build_trade_log(prices, target, funding=funding.reindex(idx), **kwargs)
    pd.testing.assert_frame_equal(aligned, log, check_exact=True)


def test_adv_fallback_fills_late_volume_gaps_like_a_full_expanding_median() -> None:
    rng = np.random.default_rng(17)
    volume = pd.Series(rng.lognormal(14.0, 1.0, size=400), index=_index(400))
    volume.iloc[200:280] = np.nan
    close = pd.Series(1.0, index=volume.index)
    adv = _causal_bar_adv_usd(close, None, volume, window=30, min_periods=5, floor_usd=1.0)
    rolled = volume.rolling(30, min_periods=5).median().shift(1)
    assert rolled.iloc[210:280].isna().any()
    expected = rolled.fillna(volume.expanding(min_periods=1).median().shift(1)).fillna(1.0)
    pd.testing.assert_series_equal(adv, expected, check_exact=True, check_names=False)


def test_bootstrap_matches_direct_resampling_with_the_same_random_stream() -> None:
    rng = np.random.default_rng(18)
    n, n_boot, block, seed = 300, 60, 8, 5
    a = _with_gaps(rng.standard_t(4, size=n) * 1e-3, rng)
    b = _with_gaps(0.5 * np.nan_to_num(a) + rng.normal(0.0, 1e-3, size=n), rng)
    keep = np.isfinite(a) & np.isfinite(b)
    m = int(keep.sum())

    def statistics(r: np.ndarray, lrv_ratio: float) -> np.ndarray:
        equity = np.cumprod(1.0 + r)
        drawdown = equity / np.maximum(np.maximum.accumulate(equity), 1.0) - 1.0
        worst = np.sort(r)
        whole = int(0.05 * m)
        tail = (worst[:whole].sum() + (0.05 * m - whole) * worst[whole]) / (0.05 * m)
        return np.array([r.mean() / r.std(ddof=1) * math.sqrt(252.0 / lrv_ratio), equity[-1], drawdown.min(), tail * 1e4])

    ratio_a, ratio_b = newey_west_lrv_ratio(a[keep]), newey_west_lrv_ratio(b[keep])
    stream = np.random.default_rng(seed)
    draws = np.empty((n_boot, 4))
    for k in range(n_boot):
        lengths = stream.geometric(1.0 / block, size=math.ceil(m / block * 2.5))
        n_blocks = int(np.searchsorted(np.cumsum(lengths), m)) + 1
        starts = stream.integers(0, m, size=n_blocks)
        path = np.concatenate([np.arange(s, s + w) % m for s, w in zip(starts, lengths[:n_blocks], strict=True)])[:m]
        draws[k] = statistics(a[keep][path], ratio_a) - statistics(b[keep][path], ratio_b)

    kwargs: dict[str, Any] = {"periods_per_year": 252.0, "n_boot": n_boot, "avg_block_len": block, "seed": seed}
    got = stationary_block_bootstrap_deltas(a, {"b": b}, **kwargs)["b"]
    observed = statistics(a[keep], ratio_a) - statistics(b[keep], ratio_b)
    names = ("delta_sharpe_ann", "delta_cum_return", "delta_max_dd", "delta_es95_bps")
    np.testing.assert_allclose([got[name] for name in names], observed, rtol=1e-10)
    for q, suffix in ((0.025, "low"), (0.975, "high")):
        ci = [f"delta_{name}" for name in (f"sharpe_ci_{suffix}", f"cum_return_ci_{suffix}", f"max_dd_ci_{suffix}", f"es95_ci_{suffix}_bps")]
        np.testing.assert_allclose([got[name] for name in ci], np.quantile(draws, q, axis=0), rtol=1e-10)
    assert got["delta_sharpe_p_gt0"] == np.mean(draws[:, 0] > 0.0)

    # Sharing the paths across benchmarks changes nothing
    c = np.where(np.isfinite(a), b, np.nan)
    shared = stationary_block_bootstrap_deltas(a, {"b": b, "c": c}, **kwargs)
    assert shared["b"] == got
    assert shared["c"] == stationary_block_bootstrap_deltas(a, {"c": c}, **kwargs)["c"]
