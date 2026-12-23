"""Invariant tests for data utilities, causal ingestion, on-chain alignment, and execution costs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.binance_data import sanitize_depth_series_causal
from src.data_ingest import (
    IngestConfig,
    read_ohlcv_file,
    resample_ohlcv_bar_close,
    sanitize_ohlcv_causal,
)
from src.execution_model import (
    EXECUTION_PRESETS,
    compute_four_leg_cost_series,
    compute_pair_cost_frame,
    get_execution_preset,
    make_fee_sensitivity_config,
    spot_borrow_cost_per_bar_bps,
)
from src.onchain import OnchainConfig, build_onchain_validation_frame
from src.utils import (
    align_open_to_close_timestamp,
    load_dataset,
    parse_symbol,
    parse_timestamp_utc,
    read_table,
    resolve_table_path,
    write_parquet,
)

FIXTURE_PARQUET = Path("data/fixtures/bybit_svb_depeg_2023_5m.parquet")
FIXTURE_META = Path("data/fixtures/bybit_svb_depeg_2023_5m_metadata.json")


def test_parse_timestamp_utc_handles_ms_us_s_and_iso() -> None:
    # 13-digit ms (<=2024 Binance), 16-digit us (2025+ Binance spot), 10-digit s, ISO string
    raw = [
        1722816000000,      # 2024-08-05 00:00:00 UTC (ms)
        1736035200000000,   # 2025-01-05 00:00:00 UTC (us)
        1678406400,         # 2023-03-10 00:00:00 UTC (s)
        "2024-03-12T12:30:00Z",
    ]
    parsed = parse_timestamp_utc(raw)
    assert parsed.notna().all()
    assert str(parsed.dt.tz) == "UTC"
    assert parsed.iloc[0] == pd.Timestamp("2024-08-05 00:00:00+00:00")
    assert parsed.iloc[1] == pd.Timestamp("2025-01-05 00:00:00+00:00")
    assert parsed.iloc[2] == pd.Timestamp("2023-03-10 00:00:00+00:00")
    assert parsed.iloc[3] == pd.Timestamp("2024-03-12 12:30:00+00:00")


def test_align_open_to_close_parse_symbol_and_resolve_table_path(tmp_path: Path) -> None:
    open_ts = pd.date_range("2024-08-05 00:00:00", periods=3, freq="5min", tz="UTC")
    close_ts = align_open_to_close_timestamp(open_ts, "5min")
    assert close_ts[0] == pd.Timestamp("2024-08-05 00:05:00+00:00")
    assert close_ts[-1] == pd.Timestamp("2024-08-05 00:15:00+00:00")

    assert parse_symbol("BTCUSDC-PERP") == ("BTC", "USDC", "PERP")
    assert parse_symbol("eth_usdt") == ("ETH", "USDT", "")
    assert parse_symbol("BTCUSD") is None

    # Prefer parquet over csv, fall back to csv when parquet absent, fail if neither exists
    df = pd.DataFrame({"a": [1.0, 2.0]}, index=close_ts[:2])
    df.index.name = "timestamp_utc"
    csv_path = tmp_path / "prices.csv"
    df.to_csv(csv_path)
    assert resolve_table_path(tmp_path, "prices") == csv_path

    pq_path = write_parquet(df, tmp_path / "prices.parquet")
    assert resolve_table_path(tmp_path, "prices") == pq_path

    with pytest.raises(FileNotFoundError):
        resolve_table_path(tmp_path, "nonexistent")


def test_sanitize_ohlcv_causal_prefix_invariant_and_preserves_svb_depeg() -> None:
    idx = pd.date_range("2023-03-11 00:01:00", periods=40, freq="1min", tz="UTC")
    closes = np.full(40, 20_000.0)
    # Real -12% SVB depeg crash move (must be PRESERVED, never dropped!)
    closes[15:] = 20_000.0 * np.exp(-0.12)
    # Single-bar corrupt >80% data glitch at bar 25 (must be DROPPED)
    closes[25] = 20_000.0 * np.exp(-0.12) * 3.0

    raw = pd.DataFrame(
        {
            "timestamp_utc": idx,
            "open": closes,
            "high": closes * 1.001,
            "low": closes * 0.999,
            "close": closes,
            "volume": np.full(40, 10.0),
            "quote_volume": closes * 10.0,
        }
    )
    cfg = IngestConfig(bar_freq="1min", max_single_bar_abs_log_return=0.50)

    clean_full = sanitize_ohlcv_causal(raw, cfg)
    # Real -12% move preserved; corrupt +200% print at idx[25] dropped
    assert idx[15] in set(clean_full["timestamp_utc"])
    assert idx[25] not in set(clean_full["timestamp_utc"])
    assert len(clean_full) == 39

    # Strict prefix invariance: perturbing tail bars [30:] does not change rows [:30]
    raw_perturbed = raw.copy()
    raw_perturbed.loc[30:, "close"] *= 1.15
    raw_perturbed.loc[30:, "high"] *= 1.15
    raw_perturbed.loc[30:, "low"] *= 1.15
    clean_pert = sanitize_ohlcv_causal(raw_perturbed, cfg)

    left = clean_full[clean_full["timestamp_utc"] < idx[30]].reset_index(drop=True)
    right = clean_pert[clean_pert["timestamp_utc"] < idx[30]].reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right)


def test_sanitize_depth_series_causal_catches_collapse_without_lookahead() -> None:
    idx = pd.date_range("2024-03-12 12:00:00", periods=100, freq="30s", tz="UTC")
    depth = np.full(100, 200_000_000.0)
    # Reproduce real Binance 2024-03-12 12:31:31 collapse ($2,612 vs $200M)
    depth[60] = 2_612.09
    ser = pd.Series(depth, index=idx, name="BTCUSDT_depth_1pct_usd")

    clean_full, n_glitches = sanitize_depth_series_causal(ser)
    assert n_glitches == 1
    assert clean_full.iloc[60] == pytest.approx(200_000_000.0)
    assert clean_full.min() >= 199_000_000.0

    # Strict causal prefix invariance: modifying future bars [75:] cannot alter [:75]
    ser_pert = ser.copy()
    ser_pert.iloc[75:] = 10.0
    clean_pert, _ = sanitize_depth_series_causal(ser_pert)
    np.testing.assert_allclose(clean_full.iloc[:75].to_numpy(), clean_pert.iloc[:75].to_numpy(), atol=0.0, rtol=0.0)


def test_execution_model_invariants_and_causality() -> None:
    ds = load_dataset(FIXTURE_PARQUET)
    prices = ds["prices"]

    # Preset coverage
    for name in EXECUTION_PRESETS:
        preset = get_execution_preset(name)
        assert preset.name == name
        assert preset.fee_bps_usdc_leg >= 0.0 and preset.fee_bps_usdt_leg >= 0.0

    cfg = EXECUTION_PRESETS["binance_usdm_vip_maker_taker"]
    costs_full = compute_pair_cost_frame(prices, asset="BTC", cfg=cfg)

    # Exact 1:1 round-trip identity (no 2x unit mismatch)
    np.testing.assert_allclose(
        costs_full["roundtrip_pair_cost_bps"].to_numpy(),
        2.0 * costs_full["one_way_pair_cost_bps"].to_numpy(),
        atol=1e-12,
    )
    assert (costs_full["one_way_pair_cost_bps"] > 0.0).all()

    # Strict causal prefix invariance (0.0 diff)
    cut = 400
    costs_pref = compute_pair_cost_frame(prices.iloc[:cut], asset="BTC", cfg=cfg)
    max_diff = float((costs_full.iloc[:cut] - costs_pref).abs().max().max())
    assert max_diff == 0.0

    # Monotone cost vs order clip size (square-root impact strictly increasing)
    small = compute_pair_cost_frame(prices, asset="BTC", cfg=make_fee_sensitivity_config(1.0, order_notional_usd=10_000.0))
    large = compute_pair_cost_frame(prices, asset="BTC", cfg=make_fee_sensitivity_config(1.0, order_notional_usd=500_000.0))
    assert (large["one_way_pair_cost_bps"].iloc[10:] > small["one_way_pair_cost_bps"].iloc[10:]).all()

    # Track B 4-leg cost strictly exceeds Track A 2-leg cost
    costs_4leg = compute_four_leg_cost_series(prices, target_asset="BTC", hedge_asset="ETH", hedge_weight=1.0, cfg=cfg)
    assert (costs_4leg["one_way_four_leg_cost_bps"] > costs_full["one_way_pair_cost_bps"]).all()
    np.testing.assert_allclose(
        costs_4leg["roundtrip_four_leg_cost_bps"].to_numpy(),
        2.0 * costs_4leg["one_way_four_leg_cost_bps"].to_numpy(),
        atol=1e-12,
    )

    # Spot borrow conversion positive and proportional to APR
    b5 = spot_borrow_cost_per_bar_bps(0.05, "5min")
    b10 = spot_borrow_cost_per_bar_bps(0.10, "5min")
    assert b5 > 0.0
    assert b10 == pytest.approx(2.0 * b5, rel=1e-12)


def test_onchain_calendar_day_lag_and_fail_closed_staleness() -> None:
    # Reproduce DefiLlama's real Aug 2024 multi-day gap (missing Aug 2-4)
    daily_gap = pd.DataFrame(
        {
            "timestamp_utc": pd.to_datetime(["2024-08-01 00:00:00+00:00", "2024-08-05 00:00:00+00:00"]),
            "onchain_usdc_price": [1.0, 0.95],  # Depeg printed on 2024-08-05
            "onchain_usdt_price": [1.0, 1.0],
        }
    )
    idx = pd.to_datetime(
        [
            "2024-08-05 12:00:00+00:00",  # Before 2024-08-05 + 1d -> sees only 2024-08-01 (age=108h > 48h -> STALE)
            "2024-08-06 00:05:00+00:00",  # After 2024-08-05 + 1d -> sees 2024-08-05 (age=24.08h <= 48h -> FRESH & DEPEG)
        ]
    )
    proxy = pd.Series([0.0, 0.05], index=idx)
    cfg = OnchainConfig(
        enabled=True,
        intraday_lag_days=1,
        max_source_age_hours=48.0,
        depeg_delta_log=0.005,
        depeg_min_consecutive=1,
        fail_closed_on_stale=True,
    )
    oc = build_onchain_validation_frame(index=idx, stablecoin_proxy=proxy, cfg=cfg, daily_override=daily_gap)

    # Bar 0: 2024-08-05 observation NOT leaked early; 2024-08-01 is >48h old -> stale & fail-closed
    assert oc["onchain_source_timestamp_utc"].iloc[0] == pd.Timestamp("2024-08-01 00:00:00+00:00")
    assert bool(oc["onchain_data_stale"].iloc[0]) is True
    assert bool(oc["onchain_data_available"].iloc[0]) is False
    assert bool(oc["onchain_guardrail_fail_closed"].iloc[0]) is True
    assert bool(oc["onchain_depeg_flag_effective"].iloc[0]) is True

    # Bar 1: calendar lag cleared -> sees 2024-08-05 depeg cleanly, fresh, not fail-closed
    assert oc["onchain_source_timestamp_utc"].iloc[1] == pd.Timestamp("2024-08-05 00:00:00+00:00")
    assert bool(oc["onchain_data_stale"].iloc[1]) is False
    assert bool(oc["onchain_data_available"].iloc[1]) is True
    assert bool(oc["onchain_guardrail_fail_closed"].iloc[1]) is False
    assert bool(oc["onchain_depeg_flag_effective"].iloc[1]) is True


def test_real_pyarrow_roundtrip_and_committed_svb_fixture_contract(tmp_path: Path) -> None:
    assert FIXTURE_PARQUET.exists(), f"Missing committed fixture: {FIXTURE_PARQUET}"
    assert FIXTURE_META.exists(), f"Missing fixture metadata: {FIXTURE_META}"

    total_kb = (FIXTURE_PARQUET.stat().st_size + FIXTURE_META.stat().st_size) / 1024.0
    assert total_kb < 150.0, f"Committed fixture exceeds 150 KB budget ({total_kb:.2f} KB)"

    ds = load_dataset(FIXTURE_PARQUET)
    prices = ds["prices"]
    meta = ds["metadata"]

    assert len(prices) == 864
    assert meta["row_count"] == 864
    assert meta["bar_freq"] == "5min"
    assert isinstance(prices.index, pd.DatetimeIndex)
    assert prices.index.name == "timestamp_utc"
    assert str(prices.index.tz) == "UTC"
    assert prices.index.is_monotonic_increasing
    assert prices.index.duplicated().sum() == 0
    assert prices.isna().sum().sum() == 0
    assert (prices.index.to_series().diff().dropna() == pd.Timedelta("5min")).all()

    # Verify real SVB depeg magnitude (>1,000 bps premium on BTCUSDC vs BTCUSDT)
    btc_prem_bps = (np.log(prices["BTCUSDC_close"]) - np.log(prices["BTCUSDT_close"])) * 1e4
    assert float(btc_prem_bps.max()) > 1000.0

    # Real pyarrow write/read round-trip equality
    out_pq = write_parquet(prices, tmp_path / "roundtrip.parquet")
    reloaded = read_table(out_pq, parse_index_utc=True)
    pd.testing.assert_frame_equal(prices, reloaded, check_freq=False)


@pytest.mark.parametrize("flag", [False, True])
@pytest.mark.parametrize("with_close_time", [False, True])
def test_open_time_column_is_stamped_at_bar_close(tmp_path: Path, flag: bool, with_close_time: bool) -> None:
    """A bar stamped at its open leaks its own close. Shifting `close_time` again delays it by a bar."""
    opens = 1_704_067_200_000 + np.arange(3) * 60_000  # 2024-01-01 00:00 UTC onward
    raw = pd.DataFrame({"open_time": opens, "close": [1.0, 2.0, 3.0], "volume": 1.0, "symbol": "BTCUSDC"})
    if with_close_time:
        raw["close_time"] = opens + 59_999
    raw.to_csv(tmp_path / "klines.csv", index=False)

    frame = read_ohlcv_file(tmp_path / "klines.csv", timestamps_are_open=flag)
    grid = pd.date_range("2024-01-01 00:01:00", periods=3, freq="1min", tz="UTC")
    bars, _ = resample_ohlcv_bar_close(frame.drop(columns="symbol"), bar_freq="1min", grid=grid)
    assert bars["close"].tolist() == [1.0, 2.0, 3.0]


def test_corrupt_first_print_does_not_erase_the_series() -> None:
    """The first close has no reference, so a bad one must not reject every good close after it."""
    closes = np.full(50, 20_000.0)
    closes[0] = 2.0
    raw = pd.DataFrame({"timestamp_utc": pd.date_range("2024-01-01 00:01:00", periods=50, freq="1min", tz="UTC"), "volume": 1.0})
    for field in ("open", "high", "low", "close", "quote_volume"):
        raw[field] = closes
    clean = sanitize_ohlcv_causal(raw, IngestConfig())
    # Bar 1 is rejected against the bad reference. Bar 2 confirms the new level.
    assert len(clean) == 49
    assert (clean["close"].iloc[1:] == 20_000.0).all()


def test_zero_ffill_limit_leaves_missing_bars_empty() -> None:
    grid = pd.date_range("2024-01-01 00:01:00", periods=3, freq="1min", tz="UTC")
    raw = pd.DataFrame({"timestamp_utc": grid[[0, 2]], "volume": 1.0})
    for field in ("open", "high", "low", "close", "quote_volume"):
        raw[field] = [1.0, 3.0]
    bars, missing = resample_ohlcv_bar_close(raw, bar_freq="1min", grid=grid, ffill_limit=0)
    np.testing.assert_array_equal(bars["close"].to_numpy(), [1.0, np.nan, 3.0])
    assert missing == pytest.approx(1 / 3)
