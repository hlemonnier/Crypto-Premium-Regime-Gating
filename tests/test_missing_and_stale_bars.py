"""Regression checks for P&L and fills around missing, stale and unpriced bars.

Failure modes covered:
- An outage longer than the ingest fill limit leaves NaN closes. The price move across the
  outage belongs to whoever held the position, for the pair and for the four-leg hedge.
- An order that falls inside an outage has no market. It fills at the first bar where every
  leg trades, so it must not earn the move that happened before it could fill.
- A forward-filled close on one leg is not a tradeable price. Two books that always agree
  must not produce a profit because one of them stopped printing.
- A missing FX observation keeps the last known USDC/USDT rate. It never means parity.
- A rate that starts late is a missing observation, not a revaluation from 1.0.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.backtest import BacktestConfig, run_tradeable_backtest
from src.data_ingest import IngestConfig, build_wide_prices_panel
from src.decomposition import DecompositionConfig, compute_log_spread, decompose_premium
from src.strategy import build_naive_signals

FREE: dict[str, Any] = {"fee_bps_per_leg": 0.0, "half_spread_bps_per_leg": 0.0, "impact_coeff": 0.0}
NAN = float("nan")


def _bars(n: int, freq: str = "5min") -> pd.DatetimeIndex:
    return pd.date_range("2024-01-01 00:05:00", periods=n, freq=freq, tz="UTC")


@pytest.mark.parametrize("track", ["2leg_direct", "4leg_hedged_rv"])
def test_position_held_through_an_outage_earns_the_full_move(track: str) -> None:
    idx = _bars(8)
    gap = [NAN, NAN, NAN]
    prices = pd.DataFrame(
        {
            "BTCUSDC_close": [100.0, 100.0, *gap, 105.0, 105.0, 105.0],
            "BTCUSDT_close": [100.0, 100.0, *gap, 102.0, 102.0, 102.0],
            "ETHUSDC_close": [10.0, 10.0, *gap, 10.1, 10.1, 10.1],
            "ETHUSDT_close": [10.0, 10.0, *gap, 10.0, 10.0, 10.0],
        },
        index=idx,
    )
    # USDC loses 2% during the outage, so the USDC leg converts at 0.98.
    rate = pd.Series([1.0, 1.0, 0.99, 0.985, 0.98, 0.98, 0.98, 0.98], index=idx)
    log, _, _ = run_tradeable_backtest(
        prices,
        pd.Series(1.0, index=idx),
        usdc_usdt_rate=rate,
        cfg=BacktestConfig(track=track, execution_delay_bars=0, **FREE),
        bar_freq="5min",
    )
    expected = -0.05 * 0.98 + 0.02
    if track == "4leg_hedged_rv":
        expected -= -0.01 * 0.98
    assert log["gross_pnl"].sum() == pytest.approx(expected, abs=1e-12)
    assert log["gross_pnl"].iloc[5] == pytest.approx(expected, abs=1e-12)


def test_order_during_an_outage_fills_at_the_first_traded_bar() -> None:
    idx = _bars(8)
    prices = pd.DataFrame(
        {
            "BTCUSDC_close": [100.0, 100.0, NAN, NAN, 105.0, 106.05, 106.05, 106.05],
            "BTCUSDT_close": [100.0] * 8,
        },
        index=idx,
    )
    target = pd.Series([0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0], index=idx)
    log, trades, _ = run_tradeable_backtest(
        prices,
        target,
        usdc_usdt_rate=pd.Series(1.0, index=idx),
        cfg=BacktestConfig(execution_delay_bars=0, **FREE),
        one_way_cost_bps=pd.Series(2.0, index=idx),
        bar_freq="5min",
    )
    assert log["pos_exec"].tolist() == [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]
    assert trades["entry_time"].iloc[0] == idx[4]
    assert log["gross_pnl"].sum() == pytest.approx(-0.01, abs=1e-12)
    assert log["costs"].iloc[4] == pytest.approx(2e-4, abs=1e-15)


@pytest.mark.parametrize("delay", [0, 1])
def test_stale_leg_does_not_create_profit(delay: int) -> None:
    n = 1440
    stamps = pd.date_range("2024-01-01 00:01:00", periods=n, freq="1min", tz="UTC")
    path = np.full(n, 100.0)
    path[600:] = 101.0

    def leg(keep: np.ndarray) -> pd.DataFrame:
        frame = pd.DataFrame({"timestamp_utc": stamps, "volume": 10.0, "quote_volume": path * 10.0})
        for field in ("open", "high", "low", "close"):
            frame[field] = path
        return frame[keep]

    everything = np.ones(n, dtype=bool)
    missing_two = everything.copy()
    missing_two[600:602] = False
    prices, _ = build_wide_prices_panel(
        {"BTCUSDC": leg(missing_two), "BTCUSDT": leg(everything)},
        start=date(2024, 1, 1),
        end=date(2024, 1, 1),
        cfg=IngestConfig(bar_freq="1min", ffill_limit=2),
    )
    signals = build_naive_signals(compute_log_spread(prices, "BTC"), entry_bps=10.0)
    assert signals["target_position"].abs().sum() > 0.0
    _, _, metrics = run_tradeable_backtest(
        prices,
        signals["target_position"],
        usdc_usdt_rate=pd.Series(1.0, index=prices.index),
        cfg=BacktestConfig(execution_delay_bars=delay, **FREE),
        bar_freq="1min",
    )
    assert metrics["gross_pnl_bps"] == pytest.approx(0.0, abs=1e-9)


def test_prices_without_volume_data_still_trade() -> None:
    idx = _bars(5)
    prices = pd.DataFrame(
        {
            "BTCUSDC_close": [100.0, 100.0, 101.0, 101.0, 101.0],
            "BTCUSDT_close": [100.0] * 5,
            "BTCUSDC_volume": [0.0] * 5,
            "BTCUSDT_volume": [0.0] * 5,
        },
        index=idx,
    )
    log, _, _ = run_tradeable_backtest(
        prices,
        pd.Series(1.0, index=idx),
        usdc_usdt_rate=pd.Series(1.0, index=idx),
        cfg=BacktestConfig(execution_delay_bars=0, **FREE),
        bar_freq="5min",
    )
    assert log["gross_pnl"].sum() == pytest.approx(-0.01, abs=1e-12)


@pytest.mark.parametrize("source", ["kalman_fused", "xsec_median", "spot_if_available"])
def test_missing_fx_observation_keeps_the_last_rate(source: str) -> None:
    idx = _bars(12)
    cols = {}
    for asset in ("BTC", "ETH", "SOL"):
        cols[f"{asset}USDC_close"] = np.full(12, 100.0 * np.exp(0.05))
        cols[f"{asset}USDT_close"] = np.full(12, 100.0)
    for asset in ("ETH", "SOL"):
        cols[f"{asset}USDC_close"][6] = np.nan
    decomp = decompose_premium(pd.DataFrame(cols, index=idx), DecompositionConfig(fx_source=source), bar_freq="5min")
    np.testing.assert_allclose(decomp["usdc_usdt_rate"].to_numpy(), np.exp(-0.05), rtol=1e-12)


def test_rate_that_starts_late_does_not_revalue_the_position() -> None:
    idx = _bars(8)
    cols = {}
    for asset in ("BTC", "ETH"):
        cols[f"{asset}USDC_close"] = np.full(8, 100.0 / 0.9)
        cols[f"{asset}USDT_close"] = np.full(8, 100.0)
    cols["ETHUSDC_close"][:4] = np.nan
    prices = pd.DataFrame(cols, index=idx)
    decomp = decompose_premium(prices, bar_freq="5min")
    _, _, metrics = run_tradeable_backtest(
        prices,
        pd.Series(1.0, index=idx),
        usdc_usdt_rate=decomp["usdc_usdt_rate"],
        cfg=BacktestConfig(execution_delay_bars=0, usdc_collateral_weight=1.0, **FREE),
        bar_freq="5min",
    )
    assert metrics["gross_pnl_bps"] == pytest.approx(0.0, abs=1e-9)
