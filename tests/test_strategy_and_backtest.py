"""Invariant tests for PAVA, OU estimation, hysteresis strategy, and tradeable USD-numeraire backtester."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.backtest import (
    BacktestConfig,
    compute_funding_differential,
    compute_portfolio_one_way_cost_bps,
    run_tradeable_backtest,
)
from src.decomposition import DecompositionConfig, decompose_premium
from src.pipeline import load_dataset
from src.regimes import RegimeConfig, build_regime_frame
from src.strategy import (
    StrategyConfig,
    build_strategy_signals,
    estimate_causal_ou_params,
    pava_isotonic_increasing,
)

FIXTURE_PARQUET = Path("data/fixtures/bybit_svb_depeg_2023_5m.parquet")


def test_pava_isotonic_monotonicity_weighted_pooling_and_unbiasedness_vs_cummax() -> None:
    # Exact weighted-mean pooling check: [4, 2] with weights [1, 3] -> [(4*1 + 2*3)/4 = 2.5, 2.5]
    y = np.array([4.0, 2.0, 5.0, 3.0, 6.0])
    w = np.array([1.0, 3.0, 2.0, 2.0, 1.0])
    iso = pava_isotonic_increasing(y, w)
    assert np.all(np.diff(iso) >= -1e-12)
    np.testing.assert_allclose(iso, np.array([2.5, 2.5, 4.0, 4.0, 6.0]), atol=1e-12)

    # On pure zero-mean noise, PAVA has strictly less upward bias than legacy np.maximum.accumulate
    rng = np.random.default_rng(99)
    pava_means = []
    cummax_means = []
    for _ in range(200):
        noise = rng.normal(0.0, 1.0, size=12)
        pava_means.append(float(np.mean(pava_isotonic_increasing(noise))))
        cummax_means.append(float(np.mean(np.maximum.accumulate(noise))))
    assert abs(np.mean(pava_means)) < 0.15
    assert np.mean(cummax_means) > 0.8
    assert np.mean(pava_means) < np.mean(cummax_means) - 0.5


def test_estimate_causal_ou_params_rejects_negative_autocorrelation_bounce() -> None:
    idx = pd.date_range("2024-01-01 00:05:00", periods=300, freq="5min", tz="UTC")
    # Pure alternating bid-ask bounce: lag-1 autocorrelation ~ -1.0
    bounce = pd.Series(np.where(np.arange(300) % 2 == 0, 0.001, -0.001), index=idx)
    cfg = StrategyConfig(ou_window_hours=12.0, ou_min_obs=30, ou_phi_min=0.05)
    ou = estimate_causal_ou_params(bounce, bar_minutes=5.0, cfg=cfg)

    post_warmup = ou.iloc[40:]
    assert (post_warmup["ou_phi"] < 0.0).all()
    # Must NOT flip negative rho into positive mean reversion!
    assert (post_warmup["reversion_fraction"] == 0.0).all()


def test_near_unit_root_reversion_uses_the_estimated_persistence() -> None:
    idx = pd.date_range("2024-01-01 00:05:00", periods=6000, freq="5min", tz="UTC")
    walk = pd.Series(np.cumsum(np.random.default_rng(3).normal(0.0, 1e-5, size=len(idx))), index=idx)
    trend = pd.Series(np.linspace(0.0, 0.01, len(idx)) ** 2, index=idx)  # explosive, so phi exceeds one
    cfg = StrategyConfig(ou_window_hours=168.0)

    for series in (walk, trend):
        ou = estimate_causal_ou_params(series, bar_minutes=5.0, cfg=cfg)
        near_unit_root = ou[ou["ou_phi"] >= cfg.ou_phi_max]
        assert not near_unit_root.empty
        expected = (1.0 - near_unit_root["ou_phi"].clip(upper=1.0) ** near_unit_root["horizon_bars"]).clip(0.0, 0.90)
        np.testing.assert_allclose(near_unit_root["reversion_fraction"], expected, atol=1e-12)
    assert (ou.loc[ou["ou_phi"] >= 1.0, "reversion_fraction"] == 0.0).all()


def test_time_stop_keeps_a_position_that_would_be_opened_again_at_once() -> None:
    n = 200
    idx = pd.date_range("2024-01-01 00:05:00", periods=n, freq="5min", tz="UTC")
    regimes = pd.DataFrame({"depeg_flag": False, "stress_flag": False}, index=idx)
    cost = pd.Series(2.0, index=idx)
    cfg = StrategyConfig(max_holding_hours=4.0, fx_reversion_weight=0.0, carry_weight=0.0)  # 48 bars

    def run(basis: np.ndarray) -> pd.DataFrame:
        decomp = pd.DataFrame({"basis_smooth": basis, "basis_vol": 1e-4}, index=idx)
        warmup = pd.DataFrame({"ou_phi": np.nan, "horizon_bars": 576, "reversion_fraction": 0.75}, index=idx)
        return build_strategy_signals(decomp, regimes, one_way_cost_bps=cost, bar_freq="5min", cfg=cfg, ou_basis=warmup)

    wide = run(np.full(n, 20e-4))
    assert (wide["target_position"] == wide["target_position"].iloc[0]).all()
    assert (wide["action"] == "Enter").sum() == 1

    # Once the edge no longer clears the entry hurdle, the stop still closes the position
    faded = run(np.where(np.arange(n) < 10, 20e-4, 3e-4))
    assert faded["target_position"].iloc[47] != 0.0
    assert (faded["target_position"].iloc[48:] == 0.0).all()


def test_build_strategy_signals_min_history_causality_deadband_and_depeg_flatten() -> None:
    ds = load_dataset(FIXTURE_PARQUET)
    prices = ds["prices"]
    decomp = decompose_premium(prices, cfg=DecompositionConfig(), bar_freq="5min")
    regimes = build_regime_frame(decomp, cfg=RegimeConfig(enable_ingarch=False, enable_hawkes=False), bar_freq="5min")
    bt_cfg = BacktestConfig(fee_bps_per_leg=1.0, half_spread_bps_per_leg=0.15)
    c1 = compute_portfolio_one_way_cost_bps(prices, bt_cfg)

    # 1. Strict PAVA min_history enforcement
    pava_cfg = StrategyConfig(
        use_pava_edge=True,
        pava_min_history=100,
        fx_reversion_weight=0.0,
        carry_weight=0.0,
    )
    sig_pava = build_strategy_signals(decomp, regimes, one_way_cost_bps=c1, bar_freq="5min", cfg=pava_cfg)
    # Before 100 matured samples can possibly accumulate, rev_edge_bps MUST be identically 0.0
    assert (sig_pava["rev_edge_bps"].iloc[:100] == 0.0).all()
    assert (sig_pava["target_position"].iloc[:100] == 0.0).all()

    # 2. Strict causal prefix invariance & immediate Risk-Off flattening on depeg_flag
    v2_cfg = StrategyConfig(use_depeg_gate=True, use_regime_gate=True, use_self_exciting_gate=False)
    sig_full = build_strategy_signals(decomp, regimes, one_way_cost_bps=c1, bar_freq="5min", cfg=v2_cfg)

    cut = 420
    decomp_p = decompose_premium(prices.iloc[:cut], cfg=DecompositionConfig(), bar_freq="5min")
    reg_p = build_regime_frame(decomp_p, cfg=RegimeConfig(enable_ingarch=False, enable_hawkes=False), bar_freq="5min")
    c1_p = compute_portfolio_one_way_cost_bps(prices.iloc[:cut], bt_cfg)
    sig_pref = build_strategy_signals(decomp_p, reg_p, one_way_cost_bps=c1_p, bar_freq="5min", cfg=v2_cfg)

    np.testing.assert_allclose(
        sig_full["target_position"].iloc[:cut].to_numpy(),
        sig_pref["target_position"].to_numpy(),
        atol=1e-12,
    )
    assert (sig_full["action"].iloc[:cut].values == sig_pref["action"].values).all()

    # Every depeg bar MUST have target_position == 0.0 and action == "Risk-Off"
    depeg_mask = regimes["depeg_flag"]
    assert int(depeg_mask.sum()) > 0
    assert (sig_full.loc[depeg_mask, "target_position"] == 0.0).all()
    assert (sig_full.loc[depeg_mask, "action"] == "Risk-Off").all()

    # 3. Hysteresis no-trade deadband: holds constant size inside deadband without Widen sawtooth
    idx = pd.date_range("2024-06-01 00:05:00", periods=30, freq="5min", tz="UTC")
    # Signal enters strong (+30 bps) at bar 5, then fluctuates gently (+18 -> +12 -> +15 bps) while holding
    dis = np.zeros(30)
    dis[5] = 0.0030
    dis[6:15] = [0.0018, 0.0012, 0.0015, 0.0010, 0.0014, 0.0009, 0.0011, 0.0008, 0.0010]
    syn_decomp = pd.DataFrame(
        {
            "basis_smooth": dis,
            "basis_raw": dis,
            "basis_vol": np.full(30, 0.0004),
            "fx_hat": np.zeros(30),
        },
        index=idx,
    )
    syn_reg = pd.DataFrame(
        {
            "depeg_flag": np.zeros(30, dtype=bool),
            "stress_flag": np.zeros(30, dtype=bool),
            "self_exciting_widen": np.zeros(30, dtype=bool),
            "self_exciting_riskoff": np.zeros(30, dtype=bool),
        },
        index=idx,
    )
    # Mark bar 8 as brief non-depeg stress: must NOT sawtooth position down to 0.25 and back up!
    syn_reg.iloc[8, syn_reg.columns.get_loc("stress_flag")] = True
    syn_sig = build_strategy_signals(
        syn_decomp,
        syn_reg,
        one_way_cost_bps=pd.Series(2.0, index=idx),
        bar_freq="5min",
        cfg=StrategyConfig(rebalance_deadband=0.40, fx_reversion_weight=0.0, carry_weight=0.0),
    )
    assert syn_sig["action"].iloc[5] == "Enter"
    entered_size = float(syn_sig["target_position"].iloc[5])
    assert entered_size > 0.0
    # Bars 6..14 stay in Hold at the EXACT SAME position size (zero sawtooth turnover!)
    assert (syn_sig["action"].iloc[6:15] == "Hold").all()
    np.testing.assert_allclose(syn_sig["target_position"].iloc[6:15].to_numpy(), entered_size, atol=1e-12)


def test_backtest_accounting_identities_usd_depeg_translation_and_active_metrics() -> None:
    idx = pd.date_range("2024-01-01 00:05:00", periods=10, freq="5min", tz="UTC")
    # Bar 2: BTCUSDT stays at 100.0; USDC depegs 10% (E: 1.0 -> 0.90), so BTCUSDC rises to 100 / 0.90 = 111.111111...
    # Exact USD-numeraire ShortPremium return:
    #   r_USDC = (100/0.9 - 100)/100 = +1/9, E_t/E_{t-1} = 0.9
    #   -r_USDC * (E_t/E_{t-1}) + r_USDT = -(1/9)*0.9 + 0 = -0.10 (-10.00% EXACTLY!)
    usdt_px = np.full(10, 100.0)
    usdc_px = np.full(10, 100.0)
    usdc_px[3:] = 100.0 / 0.90
    fx_rate = np.full(10, 1.0)
    fx_rate[3:] = 0.90

    prices = pd.DataFrame(
        {
            "BTCUSDC_close": usdc_px,
            "BTCUSDT_close": usdt_px,
            "BTCUSDC_quote_volume": np.full(10, 1e8),
            "BTCUSDT_quote_volume": np.full(10, 1e8),
        },
        index=idx,
    )
    # Enter ShortPremium (+1.0) at bar 1 (executes at bar 1 with delay=0), hold through bar 3 depeg, exit at bar 6
    target = pd.Series([0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0], index=idx)
    funding = pd.DataFrame(
        {"BTCUSDC_funding": [0.0005], "BTCUSDT_funding": [0.0001]},
        index=pd.DatetimeIndex([idx[4]], name="timestamp_utc"),
    )
    bt_cfg = BacktestConfig(execution_delay_bars=0, fee_bps_per_leg=1.0, half_spread_bps_per_leg=0.0, impact_coeff=0.0)
    c1 = pd.Series(2.0, index=idx)  # 2 bps one-way

    tlog, trades_df, met = run_tradeable_backtest(
        prices,
        target,
        usdc_usdt_rate=pd.Series(fx_rate, index=idx),
        cfg=bt_cfg,
        funding=funding,
        one_way_cost_bps=c1,
        bar_freq="5min",
    )

    # 1. Exact per-bar accounting identity: net == gross + funding - costs
    np.testing.assert_allclose(
        tlog["net_pnl"].to_numpy(),
        (tlog["gross_pnl"] + tlog["funding_pnl"] - tlog["costs"]).to_numpy(),
        atol=1e-13,
    )

    # 2. Exact -10% USD-numeraire loss on the 10% USDC depeg at bar 3
    assert tlog["gross_pnl"].iloc[3] == pytest.approx(-0.10, abs=1e-12)
    # Exact funding settlement cashflow at bar 4: +(0.0005 - 0.0001) = +0.0004
    assert tlog["funding_pnl"].iloc[4] == pytest.approx(0.0004, abs=1e-13)
    # Exact entry/exit costs: 2 bps at bar 1 and 2 bps at bar 6
    assert tlog["costs"].iloc[1] == pytest.approx(2e-4, abs=1e-13)
    assert tlog["costs"].iloc[6] == pytest.approx(2e-4, abs=1e-13)

    # 3. Compounded equity and non-positive drawdown
    expected_eq = (1.0 + tlog["net_pnl"]).cumprod()
    np.testing.assert_allclose(tlog["equity"].to_numpy(), expected_eq.to_numpy(), atol=1e-13)
    assert met["max_drawdown"] <= 0.0
    assert (tlog["equity"] > 0.0).all()

    # 4. Exact completed-trade holding duration: entered bar 1, exited bar 6 -> exact duration = 5 bars (NOT (5+1)/2!)
    assert len(trades_df) == 1
    assert int(trades_df["holding_bars"].iloc[0]) == 5
    assert met["avg_holding_bars"] == pytest.approx(5.0, abs=1e-12)

    # 5. Active-bar Sharpe MUST include entry costs (zero gross + positive cost -> NEGATIVE active Sharpe!)
    flat_prices = pd.DataFrame(
        {
            "BTCUSDC_close": np.full(10, 100.0),
            "BTCUSDT_close": np.full(10, 100.0),
            "BTCUSDC_quote_volume": np.full(10, 1e8),
            "BTCUSDT_quote_volume": np.full(10, 1e8),
        },
        index=idx,
    )
    _, _, flat_met = run_tradeable_backtest(
        flat_prices,
        target,
        usdc_usdt_rate=pd.Series(1.0, index=idx),
        cfg=bt_cfg,
        one_way_cost_bps=c1,
        bar_freq="5min",
    )
    assert flat_met["sharpe_active_bar"] < 0.0
    assert flat_met["sharpe_active_ann"] < 0.0
    ppy = (365.25 * 24 * 3600) / 300.0
    assert flat_met["sharpe_active_ann"] == pytest.approx(
        flat_met["sharpe_active_bar"] * math.sqrt(flat_met["active_ratio"] * ppy),
        rel=1e-12,
    )


def test_backtest_execution_delay_prefix_invariance_and_four_leg_accounting() -> None:
    ds = load_dataset(FIXTURE_PARQUET)
    prices = ds["prices"]
    decomp = decompose_premium(prices, cfg=DecompositionConfig(), bar_freq="5min")
    regimes = build_regime_frame(decomp, cfg=RegimeConfig(enable_ingarch=False, enable_hawkes=False), bar_freq="5min")
    bt_d1 = BacktestConfig(execution_delay_bars=1, fee_bps_per_leg=1.0)
    c1 = compute_portfolio_one_way_cost_bps(prices, bt_d1)
    sig = build_strategy_signals(decomp, regimes, one_way_cost_bps=c1, bar_freq="5min", cfg=StrategyConfig())

    # Execution delay shifting check (delay=0 vs delay=1 vs delay=2)
    log0, _, _ = run_tradeable_backtest(prices, sig["target_position"], usdc_usdt_rate=decomp["usdc_usdt_rate"], cfg=BacktestConfig(execution_delay_bars=0), one_way_cost_bps=c1, bar_freq="5min")
    log1, _, _ = run_tradeable_backtest(prices, sig["target_position"], usdc_usdt_rate=decomp["usdc_usdt_rate"], cfg=BacktestConfig(execution_delay_bars=1), one_way_cost_bps=c1, bar_freq="5min")
    log2, _, _ = run_tradeable_backtest(prices, sig["target_position"], usdc_usdt_rate=decomp["usdc_usdt_rate"], cfg=BacktestConfig(execution_delay_bars=2), one_way_cost_bps=c1, bar_freq="5min")
    np.testing.assert_allclose(log1["pos_exec"].iloc[1:].to_numpy(), log0["pos_exec"].iloc[:-1].to_numpy(), atol=1e-12)
    np.testing.assert_allclose(log2["pos_exec"].iloc[2:].to_numpy(), log0["pos_exec"].iloc[:-2].to_numpy(), atol=1e-12)

    # End-to-end no-lookahead prefix invariance on real SVB fixture
    cut = 432
    d_p = decompose_premium(prices.iloc[:cut], cfg=DecompositionConfig(), bar_freq="5min")
    r_p = build_regime_frame(d_p, cfg=RegimeConfig(enable_ingarch=False, enable_hawkes=False), bar_freq="5min")
    c_p = compute_portfolio_one_way_cost_bps(prices.iloc[:cut], bt_d1)
    s_p = build_strategy_signals(d_p, r_p, one_way_cost_bps=c_p, bar_freq="5min", cfg=StrategyConfig())
    log_pref, _, _ = run_tradeable_backtest(prices.iloc[:cut], s_p["target_position"], usdc_usdt_rate=d_p["usdc_usdt_rate"], cfg=bt_d1, one_way_cost_bps=c_p, bar_freq="5min")
    for col in ("pos_exec", "gross_pnl", "costs", "net_pnl", "equity", "drawdown"):
        np.testing.assert_allclose(log1[col].iloc[:cut].to_numpy(), log_pref[col].to_numpy(), atol=1e-11)

    # Track B 4-leg RV explicitly charges all 4 legs of cost AND 4 legs of funding
    idx_small = prices.index[:20]
    sub_p = prices.iloc[:20]
    sub_fx = decomp["usdc_usdt_rate"].iloc[:20]
    sub_pos = pd.Series([0.0, 1.0, 1.0, 1.0, 1.0, 0.0] + [0.0] * 14, index=idx_small)
    syn_funding = pd.DataFrame(
        {
            "BTCUSDC_funding": [0.0005],
            "BTCUSDT_funding": [0.0001],
            "ETHUSDC_funding": [0.0002],
            "ETHUSDT_funding": [0.0003],
        },
        index=pd.DatetimeIndex([idx_small[3]], name="timestamp_utc"),
    )
    bt_2 = BacktestConfig(track="2leg_direct", execution_delay_bars=0, fee_bps_per_leg=2.0, half_spread_bps_per_leg=0.0, impact_coeff=0.0)
    bt_4 = BacktestConfig(track="4leg_hedged_rv", hedge_asset="ETH", hedge_weight=1.0, execution_delay_bars=0, fee_bps_per_leg=2.0, half_spread_bps_per_leg=0.0, impact_coeff=0.0)
    t2, _, _ = run_tradeable_backtest(sub_p, sub_pos, usdc_usdt_rate=sub_fx, cfg=bt_2, funding=syn_funding, bar_freq="5min")
    t4, _, _ = run_tradeable_backtest(sub_p, sub_pos, usdc_usdt_rate=sub_fx, cfg=bt_4, funding=syn_funding, bar_freq="5min")

    # 4-leg cost is exactly 2x 2-leg cost when fee_bps_per_leg=2, spread=0, impact=0, hedge_weight=1
    assert t4["costs"].sum() == pytest.approx(2.0 * t2["costs"].sum(), rel=1e-12)
    # 4-leg funding = (BTC_USDC - BTC_USDT) - 1.0 * (ETH_USDC - ETH_USDT) = (+0.0004) - (-0.0001) = +0.0005
    assert t2["funding_pnl"].iloc[3] == pytest.approx(0.0004, abs=1e-13)
    assert t4["funding_pnl"].iloc[3] == pytest.approx(0.0005, abs=1e-13)


def test_funding_settles_each_leg_on_its_own_schedule() -> None:
    """A settlement on one leg is a real cash flow even when the other leg has none at that time."""
    idx = pd.date_range("2024-01-01 00:05:00", periods=6, freq="5min", tz="UTC")
    prices = pd.DataFrame({f"{a}{q}_close": 100.0 for a in ("BTC", "ETH") for q in ("USDC", "USDT")}, index=idx)
    nan = float("nan")
    funding = pd.DataFrame(
        {
            "BTCUSDC_funding": [0.0005, 0.0003, nan],
            "BTCUSDT_funding": [nan, 0.0001, 0.0002],
            "ETHUSDC_funding": [nan, 0.0004, nan],
            "ETHUSDT_funding": [nan, 0.0001, 0.0001],
        },
        index=idx[[2, 3, 4]],
    )
    expected = {"2leg_direct": [0.0005, 0.0002, -0.0002], "4leg_hedged_rv": [0.0005, -0.0001, -0.0001]}
    latest = {"2leg_direct": [0.0, 0.0002, 0.0001], "4leg_hedged_rv": [0.0, -0.0001, -0.0002]}
    for track, flows in expected.items():
        cfg = BacktestConfig(track=track, execution_delay_bars=0)
        log, _, _ = run_tradeable_backtest(
            prices, pd.Series(1.0, index=idx), usdc_usdt_rate=pd.Series(1.0, index=idx), cfg=cfg, funding=funding, bar_freq="5min"
        )
        np.testing.assert_allclose(log["funding_pnl"].iloc[2:5].to_numpy(), flows, atol=1e-15)
        _, known = compute_funding_differential(idx, funding, cfg)
        np.testing.assert_allclose(known.iloc[2:5].to_numpy(), latest[track], atol=1e-15)


def test_spot_borrow_rate_is_charged_on_every_held_short_leg() -> None:
    idx = pd.date_range("2024-01-01 00:05:00", periods=4, freq="5min", tz="UTC")
    prices = pd.DataFrame({f"{a}{q}_close": 100.0 for a in ("BTC", "ETH") for q in ("USDC", "USDT")}, index=idx)
    per_bar = 0.05 / (365.25 * 24 * 12)
    for track, short_legs in (("2leg_direct", 1.0), ("4leg_hedged_rv", 2.0)):
        cfg = BacktestConfig(track=track, execution_delay_bars=0, spot_short_borrow_apr=0.05)
        position = pd.Series([0.0, 1.0, -0.5, 0.0], index=idx)
        log, _, _ = run_tradeable_backtest(prices, position, usdc_usdt_rate=pd.Series(1.0, index=idx), cfg=cfg, bar_freq="5min")
        np.testing.assert_allclose(log["funding_pnl"], np.array([0.0, 0.0, -1.0, -0.5]) * short_legs * per_bar, rtol=1e-12)


def test_sortino_uses_downside_deviation_over_all_bars() -> None:
    """Averaging only the losing bars overstates downside risk and can push Sortino below Sharpe."""
    idx = pd.date_range("2024-01-01 00:05:00", periods=6, freq="5min", tz="UTC")
    # A held long-USDT leg returns +2%, -1%, +2%, 0%. The first two bars are flat, then entered.
    usdt = np.array([100.0, 100.0, 102.0, 102.0 * 0.99, 102.0 * 0.99 * 1.02, 102.0 * 0.99 * 1.02])
    prices = pd.DataFrame({"BTCUSDC_close": 100.0, "BTCUSDT_close": usdt}, index=idx)
    log, _, metrics = run_tradeable_backtest(
        prices,
        pd.Series([0.0, 1.0, 1.0, 1.0, 1.0, 1.0], index=idx),
        usdc_usdt_rate=pd.Series(1.0, index=idx),
        cfg=BacktestConfig(execution_delay_bars=0),
        one_way_cost_bps=pd.Series(0.0, index=idx),
        bar_freq="5min",
    )
    np.testing.assert_allclose(log["net_pnl"].to_numpy(), [0.0, 0.0, 0.02, -0.01, 0.02, 0.0], atol=1e-12)
    bars_per_year = 365.25 * 24 * 12
    assert metrics["sortino_ann"] == pytest.approx(0.005 / math.sqrt(0.0001 / 6) * math.sqrt(bars_per_year), rel=1e-9)
    assert metrics["sortino_ann"] > metrics["sharpe_ann"]
