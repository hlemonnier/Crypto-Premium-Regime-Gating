"""Tests for the calibrated-edge rule and the cross-pair comparison that evaluates it."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.backtest import BacktestConfig
from src.evaluation import daily_returns, run_cross_pair_comparison
from src.pipeline import load_config, run_holdout_study
from src.strategy import CalibratedEdgeConfig, build_calibrated_edge_signals

ASSETS = ("BTC", "ETH", "SOL")


def _signals(edge_bps: list[float], *, hurdle_bps: float = 4.0, depeg_at: int | None = None) -> pd.DataFrame:
    """Run the rule on an unsmoothed basis path, so the edge equals the basis."""
    idx = pd.date_range("2024-01-01 01:00", periods=len(edge_bps), freq="1h", tz="UTC")
    decomp = pd.DataFrame({"p_raw": np.array(edge_bps) * 1e-4, "fx_spot": 0.0, "fx_xsec": 0.0}, index=idx)
    regimes = pd.DataFrame({"depeg_flag": np.arange(len(idx)) == depeg_at}, index=idx)
    cost = pd.Series(hurdle_bps / 2.0, index=idx)
    cfg = CalibratedEdgeConfig(smooth_halflife_minutes=1e-6)
    # A half-life of one bar is the shortest the rule allows, so undo it in the input
    p = decomp["p_raw"].to_numpy()
    decomp["p_raw"] = np.concatenate([[p[0]], 2.0 * p[1:] - p[:-1]])
    return build_calibrated_edge_signals(decomp, regimes, one_way_cost_bps=cost, bar_freq="1h", cfg=cfg)


def test_rule_enters_above_round_trip_cost_and_exits_past_zero() -> None:
    sig = _signals([3.9, 4.1, 0.5, -1.0, -1.6, -3.0, -4.5, 1.0, 1.6, 0.0])
    np.testing.assert_allclose(sig["expected_edge_bps"], [3.9, 4.1, 0.5, -1.0, -1.6, -3.0, -4.5, 1.0, 1.6, 0.0], atol=1e-9)
    assert sig["target_position"].tolist() == [0, 1, 1, 1, 0, 0, -1, -1, 0, 0]
    assert sig["action"].tolist() == ["Flat", "Enter", "Hold", "Hold", "Flat", "Flat", "Enter", "Hold", "Flat", "Flat"]


def test_rule_is_flat_during_a_depeg() -> None:
    sig = _signals([6.0, 6.0, 6.0, 6.0], depeg_at=2)
    assert sig["target_position"].tolist() == [1, 1, 0, 1]
    assert sig["action"].tolist() == ["Enter", "Hold", "Risk-Off", "Enter"]


def test_edge_weighs_stablecoin_basis_and_funding_parts() -> None:
    idx = pd.date_range("2024-01-01 01:00", periods=5, freq="1h", tz="UTC")
    decomp = pd.DataFrame({"p_raw": 9e-4, "fx_spot": 6e-4, "fx_xsec": 100e-4}, index=idx)
    decomp.loc[idx[3]:, "fx_spot"] = np.nan
    decomp.loc[idx[3]:, "fx_xsec"] = 6e-4  # other pairs stand in for a missing spot rate
    regimes = pd.DataFrame({"depeg_flag": False}, index=idx)
    funding = pd.Series([1e-4], index=idx[1:2])
    sig = build_calibrated_edge_signals(
        decomp, regimes, one_way_cost_bps=pd.Series(2.0, index=idx), funding_diff_8h=funding, bar_freq="1h"
    )
    # 0.5 * 6 + 1.0 * (9 - 6), then + 2.0 * 1 once the settlement is known
    np.testing.assert_allclose(sig["expected_edge_bps"], [6.0, 8.0, 8.0, 8.0, 8.0])


def _hourly_panel(months: int, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-03-01 01:00", pd.Timestamp("2024-03-01") + pd.DateOffset(months=months), freq="1h", tz="UTC")
    n = len(idx)
    cols: dict[str, np.ndarray] = {"USDCUSDT_close": np.exp(-np.clip(np.cumsum(rng.normal(0.0, 5e-5, n)), -1e-3, 1e-3))}
    for asset, price in (("BTC", 60_000.0), ("ETH", 3_000.0), ("SOL", 150.0)):
        basis = np.zeros(n)
        for t in range(1, n):
            basis[t] = 0.95 * basis[t - 1] + rng.normal(0.0, 3e-4)
        usdt = price * np.exp(np.cumsum(rng.normal(0.0, 3e-3, n)))
        for quote, px in (("USDT", usdt), ("USDC", usdt * np.exp(basis) / cols["USDCUSDT_close"])):
            cols[f"{asset}{quote}_close"] = px
            cols[f"{asset}{quote}_volume"] = np.full(n, 1e7) / px
            cols[f"{asset}{quote}_quote_volume"] = np.full(n, 1e7)
    return pd.DataFrame(cols, index=idx.rename("timestamp_utc"))


def test_each_window_is_a_separate_account_and_the_book_averages_the_pairs() -> None:
    prices = _hourly_panel(3)
    split = pd.Timestamp("2024-04-15", tz="UTC")
    kwargs: dict[str, Any] = {"assets": ASSETS, "backtest_cfg": BacktestConfig(fee_bps_per_leg=0.5), "bar_freq": "1h"}
    res = run_cross_pair_comparison(
        prices, windows={"before": (prices.index[0], split), "after": (split, prices.index[-1])}, scenarios=[(0.5, 1), (2.0, 1)], **kwargs
    )
    summary, returns = res["summary"], res["returns"]
    assert len(summary) == 2 * 2 * 3 * 4  # windows, scenarios, rules, pairs and book
    assert (summary.loc[(summary["rule"] == "calibrated_edge") & (summary["pair"] == "BTC"), "n_entries"] > 0).all()

    for window, inside in (("before", prices.index[1:] <= split), ("after", prices.index[1:] > split)):
        part = returns.filter(like=f"{window}/")
        assert part.index[part.notna().all(axis=1)].equals(prices.index[1:][inside])
        for rule in ("naive_2leg", "upgraded_v2", "calibrated_edge"):
            pairs = part[[f"{window}/{rule}/{a}" for a in ASSETS]]
            np.testing.assert_allclose(part[f"{window}/{rule}/book"].dropna(), pairs.dropna().mean(axis=1), atol=1e-15)
    accounts = summary["net_return_bps"] - (summary["gross_pnl_bps"] + summary["funding_pnl_bps"] - summary["costs_bps"])
    assert accounts.abs().max() < 3.0  # compounding only

    # Data after the split cannot change the first account
    changed = prices.copy()
    changed.loc[changed.index > split, "BTCUSDC_close"] *= 1.02
    again = run_cross_pair_comparison(changed, windows={"before": (prices.index[0], split)}, scenarios=[(0.5, 1)], **kwargs)
    expected = returns.filter(like="before/").dropna()
    pd.testing.assert_frame_equal(again["returns"], expected, check_exact=True, check_freq=False)


def test_daily_returns_compound_and_count_midnight_in_the_day_before() -> None:
    idx = pd.date_range("2024-01-01 12:00", periods=4, freq="12h", tz="UTC")
    daily = daily_returns(pd.Series([0.01, 0.02, 0.0, -0.01], index=idx))
    assert daily.index.tolist() == [pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2024-01-02", tz="UTC")]
    np.testing.assert_allclose(daily, [1.01 * 1.02 - 1.0, -0.01])


def test_holdout_study_writes_its_tables(tmp_path: Path) -> None:
    dataset = tmp_path / "panel"
    dataset.mkdir()
    _hourly_panel(5).to_parquet(dataset / "prices.parquet")
    config = load_config("configs/config.yaml")
    config["holdout"] = {**config["holdout"], "assets": list(ASSETS), "development_end": "2024-05-15", "bootstrap_block_days": [5]}
    config["walkforward"] = {"grid": {"entry_cost_multiplier": [1.0, 1.5]}, "min_train_trades": 1}

    tables = run_holdout_study(config, dataset_path=dataset, output_dir=tmp_path / "out", n_boot=20)
    for name, table in tables.items():
        assert len(pd.read_csv(tmp_path / "out" / "holdout" / f"{name}.csv")) == len(table) > 0
    rules = tables["fixed_rules"]
    assert rules.groupby(["fee_bps_per_leg", "execution_delay_bars"]).ngroups == 6

    # The interval is centred on the return that the fixed-rules table reports
    base = rules[(rules["window"] == "holdout") & (rules["fee_bps_per_leg"] == 1.0) & (rules["execution_delay_bars"] == 1)]
    book = base.set_index(["rule", "pair"]).loc[("calibrated_edge", "book"), "net_return_bps"]
    boot = tables["bootstrap"].set_index(["pair", "benchmark"])
    assert boot.loc[("book", "cash"), "delta_net_bps"] == pytest.approx(book)
