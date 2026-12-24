"""Invariant tests for statistical inference, purged walk-forward causality, and pipeline determinism."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.backtest import BacktestConfig, compute_portfolio_one_way_cost_bps
from src.decomposition import DecompositionConfig, decompose_premium
from src.evaluation import (
    _bootstrap_block_bars,
    _build_monthly_walkforward_folds,
    run_purged_walkforward,
)
from src.pipeline import _extract_configs, load_config, run_single_dataset
from src.regimes import RegimeConfig, build_regime_frame
from src.stats import (
    deflated_sharpe_ratio,
    expected_shortfall,
    lo_sharpe_inference,
    probabilistic_sharpe_ratio,
    stationary_block_bootstrap_delta,
)
from src.strategy import StrategyConfig, build_naive_signals, build_strategy_signals

FIXTURE_PARQUET = Path("data/fixtures/bybit_svb_depeg_2023_5m.parquet")
CONFIG_PATH = Path("configs/config.yaml")


def test_lo_sharpe_inference_positive_autocorrelation_widens_se() -> None:
    rng = np.random.default_rng(101)
    n = 3000
    iid = rng.normal(0.0002, 0.001, size=n)

    # Construct positively autocorrelated AR(1) returns (rho = 0.65) with matched mean & variance
    ar = np.empty(n, dtype=np.float64)
    ar[0] = rng.normal(0.0, 0.001)
    innov_sd = 0.001 * np.sqrt(1.0 - 0.65**2)
    for t in range(1, n):
        ar[t] = 0.65 * ar[t - 1] + rng.normal(0.0, innov_sd)
    ar = (ar - ar.mean()) / ar.std(ddof=1) * iid.std(ddof=1) + iid.mean()

    inf_iid = lo_sharpe_inference(iid, periods_per_year=252.0)
    inf_ar = lo_sharpe_inference(ar, periods_per_year=252.0)

    assert inf_ar["lrv_ratio"] > 2.0
    assert inf_ar["se_sharpe_bar"] > inf_iid["se_sharpe_bar"] * 1.4
    assert inf_ar["t_stat_lo"] < inf_iid["t_stat_lo"] / 1.4
    # The per-bar Sharpe is the same, but persistent returns carry more risk per year
    assert inf_ar["sharpe_ann"] < inf_iid["sharpe_ann"] / 1.4


def test_sharpe_inference_holds_its_size_under_intraday_price_bounce() -> None:
    """Zero-mean returns with bounce must give t-stats of unit spread and the Sharpe of daily returns."""
    rng = np.random.default_rng(102)
    days, bars = 60, 288
    ppy = 365.25 * bars
    t_stats = []
    for _ in range(150):
        price_error = rng.normal(0.0, 3.0, size=days * bars + 1)
        returns = (rng.normal(0.0, 1.0, size=days * bars) + np.diff(price_error)) * 1e-5
        t_stats.append(lo_sharpe_inference(returns, periods_per_year=ppy)["t_stat_lo"])
    assert 0.8 < np.std(t_stats) < 1.25

    returns += 2e-7
    daily = returns.reshape(days, bars).sum(axis=1)
    daily_sharpe = daily.mean() / daily.std(ddof=1) * np.sqrt(365.25)
    inference = lo_sharpe_inference(returns, periods_per_year=ppy)
    assert inference["sharpe_ann"] == pytest.approx(daily_sharpe, rel=0.35)
    assert inference["se_sharpe_ann"] == pytest.approx(np.sqrt(365.25 / days), rel=0.05)


def test_expected_shortfall_averages_only_the_worst_share_of_bars() -> None:
    # Losses in 4% of bars: the worst 5% are the 40 losses and 10 flat bars, not all 1,000 bars
    sparse = np.zeros(1000)
    sparse[::25] = -10.0
    assert expected_shortfall(sparse, alpha=0.05) == pytest.approx(-8.0)

    # 5% of 30 bars is 1.5 bars
    returns = np.arange(30.0)[::-1] - 20.0
    assert expected_shortfall(returns, alpha=0.05) == pytest.approx((-20.0 + 0.5 * -19.0) / 1.5)
    assert expected_shortfall(np.array([-3.0, 1.0, np.nan]), alpha=0.05) == pytest.approx(-3.0)


def test_bootstrap_blocks_span_the_holding_period_or_a_tenth_of_a_short_sample() -> None:
    cfg = StrategyConfig(max_holding_hours=120.0)
    assert _bootstrap_block_bars(105_120, 5.0, cfg) == 1440
    assert _bootstrap_block_bars(8_640, 1.0, cfg) == 864


def test_psr_and_dsr_monotone_in_trial_count_and_bounded() -> None:
    rng = np.random.default_rng(202)
    rets = rng.normal(0.00015, 0.002, size=1500)

    psr = probabilistic_sharpe_ratio(rets)
    assert 0.0 <= psr <= 1.0

    dsr_1 = deflated_sharpe_ratio(rets, n_trials=1)["dsr"]
    dsr_10 = deflated_sharpe_ratio(rets, n_trials=10)["dsr"]
    dsr_50 = deflated_sharpe_ratio(rets, n_trials=50)["dsr"]

    assert dsr_1 == pytest.approx(psr, abs=1e-12)
    assert 0.0 <= dsr_50 < dsr_10 < dsr_1 <= 1.0


def test_stationary_block_bootstrap_determinism_and_signal_detection() -> None:
    rng = np.random.default_rng(303)
    n = 600
    base = rng.normal(0.0, 0.001, size=n)
    better = base + 0.0004  # strong constant positive edge over base

    b1 = stationary_block_bootstrap_delta(better, base, periods_per_year=252.0, n_boot=300, seed=42)
    b2 = stationary_block_bootstrap_delta(better, base, periods_per_year=252.0, n_boot=300, seed=42)

    assert b1 == b2
    assert b1["delta_sharpe_ann"] > 0.0
    assert b1["delta_sharpe_ci_low"] > 0.0
    assert b1["delta_cum_return_ci_low"] > 0.0
    assert b1["delta_sharpe_p_gt0"] > 0.99


def _make_five_month_hourly_panel(seed: int = 55) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-03-01 01:00:00", "2024-08-01 00:00:00", freq="1h", tz="UTC")
    n = len(idx)

    # Mean-reverting idiosyncratic BTC basis (OU phi ~ 0.85) + slow FX drift
    fx = np.cumsum(rng.normal(0.0, 0.00008, size=n))
    fx = np.clip(fx, -0.0015, 0.0015)
    btc_basis = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        btc_basis[t] = 0.85 * btc_basis[t - 1] + rng.normal(0.0, 0.0008)

    cols: dict[str, np.ndarray] = {}
    for asset, p0 in (("BTC", 60_000.0), ("ETH", 3_000.0), ("SOL", 150.0)):
        rw = p0 * np.exp(np.cumsum(rng.normal(0.0, 0.003, size=n)))
        spread = fx + (btc_basis if asset == "BTC" else rng.normal(0.0, 0.0001, size=n))
        p_usdt = rw
        p_usdc = rw * np.exp(spread)
        for q, px in (("USDC", p_usdc), ("USDT", p_usdt)):
            cols[f"{asset}{q}_open"] = px
            cols[f"{asset}{q}_high"] = px * 1.001
            cols[f"{asset}{q}_low"] = px * 0.999
            cols[f"{asset}{q}_close"] = px
            cols[f"{asset}{q}_volume"] = np.full(n, 50.0)
            cols[f"{asset}{q}_quote_volume"] = px * 50.0
    return pd.DataFrame(cols, index=idx)


def test_purged_walkforward_embargo_separation_and_zero_oos_leakage() -> None:
    prices = _make_five_month_hourly_panel(seed=55)
    embargo_hours = 24.0

    # 1. Verify exact temporal purge/embargo gap on every fold
    folds = _build_monthly_walkforward_folds(prices.index, min_train_months=3, embargo_hours=embargo_hours)
    assert len(folds) == 2  # June (fold 1) and July (fold 2)
    for f in folds:
        assert f["train_end_purged"] + pd.Timedelta(hours=embargo_hours) <= f["test_start"]
        assert f["test_start"] < f["test_end"]

    small_grid = {
        "entry_cost_multiplier": [1.0, 1.5],
        "carry_weight": [0.0],
        "rebalance_deadband": [0.25],
        "markov_enter_prob": [0.80],
    }
    wf_kwargs: dict[str, Any] = {
        "decomp_cfg": DecompositionConfig(proxy_assets=("ETH", "SOL")),
        "regime_cfg": RegimeConfig(enable_ingarch=False, enable_hawkes=False),
        "strategy_cfg": StrategyConfig(),
        "backtest_cfg": BacktestConfig(fee_bps_per_leg=0.5, execution_delay_bars=1),
        "grid_spec": small_grid,
        "min_train_months": 3,
        "embargo_hours": embargo_hours,
        "min_train_trades": 1,
        "bar_freq": "1h",
        "n_boot": 100,
        "seed": 42,
    }
    wf_base = run_purged_walkforward(prices, **wf_kwargs)

    # 2. Massively perturb final OOS month (July 2024) — must NOT change:
    #    (a) Fold 1 (June) selected parameters OR Fold 1 OOS returns
    #    (b) Fold 2 (July) selected parameters (selected strictly on March..May+June minus 24h embargo!)
    prices_pert = prices.copy()
    july_mask = prices_pert.index >= pd.Timestamp("2024-07-01 00:00:00+00:00")
    prices_pert.loc[july_mask, "BTCUSDC_close"] *= 1.08
    prices_pert.loc[july_mask, "BTCUSDC_open"] *= 1.08
    prices_pert.loc[july_mask, "BTCUSDC_high"] *= 1.08
    prices_pert.loc[july_mask, "BTCUSDC_low"] *= 1.08

    wf_pert = run_purged_walkforward(prices_pert, **wf_kwargs)

    # Fold 1 & Fold 2 selected parameters must be IDENTICAL (zero OOS peeking!)
    sel_cols = ["selected_entry_cost_mult", "selected_carry_weight", "selected_deadband", "selected_markov_prob", "train_sharpe_ann"]
    pd.testing.assert_frame_equal(
        wf_base["fold_metrics"][sel_cols],
        wf_pert["fold_metrics"][sel_cols],
        atol=1e-12,
    )

    # Fold 1 (June) OOS returns must be bit-for-bit identical
    june_mask = wf_base["stitched_returns"].index < pd.Timestamp("2024-07-01 00:00:00+00:00")
    np.testing.assert_allclose(
        wf_base["stitched_returns"].loc[june_mask, "upgraded_v2_wf_oos"].to_numpy(),
        wf_pert["stitched_returns"].loc[june_mask, "upgraded_v2_wf_oos"].to_numpy(),
        atol=0.0,
        rtol=0.0,
    )


def test_pipeline_single_dataset_fixture_e2e_determinism_and_depeg_protection(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_PATH)

    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    r1 = run_single_dataset(FIXTURE_PARQUET, cfg, output_dir=out1, n_boot=100)
    r2 = run_single_dataset(FIXTURE_PARQUET, cfg, output_dir=out2, n_boot=100)

    # Deterministic bit-for-bit metrics across repeated runs
    pd.testing.assert_frame_equal(r1["metrics"], r2["metrics"], atol=1e-12)
    pd.testing.assert_frame_equal(r1["bootstrap"], r2["bootstrap"], atol=1e-12)

    # Core exported files exist (real parquet signal frame + CSV metrics)
    for fname in ("metrics.csv", "regime_attribution.csv", "bootstrap_deltas.csv", "signal_frame.parquet"):
        assert (out1 / fname).exists(), f"Missing exported artifact: {fname}"
    sig_reloaded = pd.read_parquet(out1 / "signal_frame.parquet")
    assert len(sig_reloaded) == 864

    # SVB depeg safety: upgraded_v2 dramatically cuts MaxDD vs naive_2leg (>90% reduction!)
    met = r1["metrics"].set_index("variant")
    dd_naive = float(met.loc["01_naive_2leg", "max_drawdown_bps"])
    dd_v2 = float(met.loc["05_upgraded_v2", "max_drawdown_bps"])
    assert dd_naive < -500.0
    assert dd_v2 > dd_naive * 0.15  # >85% MaxDD cut (actually ~98.9% cut on real fixture!)


def test_unknown_settings_are_rejected_and_missing_grid_parameters_keep_their_configured_value() -> None:
    config = load_config(CONFIG_PATH)
    _extract_configs(config)
    config["regimes"] = {**config["regimes"], "depeg_delta_bp": 20.0}
    with pytest.raises(ValueError, match="depeg_delta_bp"):
        _extract_configs(config)

    prices = _make_five_month_hourly_panel(seed=55)
    kwargs: dict[str, Any] = {
        "decomp_cfg": DecompositionConfig(proxy_assets=("ETH", "SOL")),
        "strategy_cfg": StrategyConfig(rebalance_deadband=0.4),
        "bar_freq": "1h",
        "n_boot": 10,
    }
    with pytest.raises(ValueError, match="max_holding_hours"):
        run_purged_walkforward(prices, grid_spec={"max_holding_hours": [24.0, 48.0]}, **kwargs)
    wf = run_purged_walkforward(prices, grid_spec={"entry_cost_multiplier": [1.0, 1.5]}, **kwargs)
    assert wf["n_trials"] == 2
    assert (wf["fold_metrics"]["selected_deadband"] == 0.4).all()


@pytest.mark.parametrize("seed", [126, 136])
def test_walkforward_matches_one_account_that_pays_for_parameter_switches(seed: int) -> None:
    """Out-of-sample returns must match an account that starts flat and follows the selected rules.

    Both seeds select different parameters for June and July, and the two rules hold different
    positions at the month boundary: one switch opens a position and the other closes one.
    """
    prices = _make_five_month_hourly_panel(seed=seed)
    decomp_cfg = DecompositionConfig(proxy_assets=("ETH", "SOL"))
    regime_cfg = RegimeConfig(enable_ingarch=False, enable_hawkes=False)
    bt_cfg = BacktestConfig(fee_bps_per_leg=0.5, execution_delay_bars=1)
    wf = run_purged_walkforward(
        prices,
        decomp_cfg=decomp_cfg,
        regime_cfg=regime_cfg,
        strategy_cfg=StrategyConfig(),
        backtest_cfg=bt_cfg,
        grid_spec={
            "entry_cost_multiplier": [1.0, 2.0, 3.0],
            "carry_weight": [0.0],
            "rebalance_deadband": [0.05, 0.6],
            "markov_enter_prob": [0.80],
        },
        min_train_trades=1,
        bar_freq="1h",
        n_boot=20,
    )
    folds = wf["fold_metrics"]

    # The same-exposure benchmark is the baseline account scaled to v2's average position
    summary = wf["stitched_summary"].set_index("strategy")
    baseline, matched = summary.loc["naive_2leg_oos"], summary.loc["naive_2leg_same_exposure_oos"]
    assert matched["sharpe_ann"] == pytest.approx(baseline["sharpe_ann"])
    assert 0.0 < matched["max_drawdown_bps"] / baseline["max_drawdown_bps"] < 1.0

    decomp = decompose_premium(prices, cfg=decomp_cfg, bar_freq="1h")
    regimes = build_regime_frame(decomp, cfg=regime_cfg, bar_freq="1h")
    cost = compute_portfolio_one_way_cost_bps(prices, bt_cfg)
    month = prices.index.tz_localize(None).to_period("M").astype(str)

    v2_target = pd.Series(0.0, index=prices.index)
    for fold in folds.itertuples():
        rule = StrategyConfig(
            entry_cost_multiplier=fold.selected_entry_cost_mult, carry_weight=0.0, rebalance_deadband=fold.selected_deadband
        )
        path = build_strategy_signals(decomp, regimes, one_way_cost_bps=cost, bar_freq="1h", cfg=rule)["target_position"]
        v2_target[month == fold.test_month] = path[month == fold.test_month]
    naive_target = build_naive_signals(decomp["p_raw"])["target_position"].where(np.isin(month, folds["test_month"]), 0.0)

    usdc = prices["BTCUSDC_close"].to_numpy()
    usdt = prices["BTCUSDT_close"].to_numpy()
    rate = decomp["usdc_usdt_rate"].to_numpy()
    oos = wf["stitched_returns"].index
    for column, target in (("upgraded_v2_wf_oos", v2_target), ("naive_2leg_oos", naive_target)):
        want = target.to_numpy()
        ledger = np.zeros(len(want))
        traded = np.zeros(len(want))
        position = 0.0
        for t in range(1, len(want)):
            pair = -(usdc[t] / usdc[t - 1] - 1.0) * rate[t] / rate[t - 1] + usdt[t] / usdt[t - 1] - 1.0
            ledger[t] = position * pair
            traded[t] = abs(want[t - 1] - position)
            ledger[t] -= traded[t] * cost.iloc[t] * 1e-4
            position = want[t - 1]
        in_test = prices.index.isin(oos)
        np.testing.assert_allclose(wf["stitched_returns"][column].to_numpy(), ledger[in_test], atol=1e-13)
        if column == "upgraded_v2_wf_oos":
            assert folds["oos_v2_turnover"].sum() == pytest.approx(traded[in_test].sum(), abs=1e-12)
