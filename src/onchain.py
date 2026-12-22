"""Optional secondary daily on-chain stablecoin cross-check via DefiLlama.

Notes on microstructure & causality:
- DefiLlama `stablecoinprices` is strictly a daily (~00:00 UTC) series that occasionally
  contains multi-day gaps (e.g., 2024-08-01..2024-08-04).
- It MUST NOT be used as a primary intraday trading signal; use Binance `USDCUSDT` spot
  klines and cross-asset perp/spot spreads for real-time depeg detection.
- Lagging is performed by **calendar time** (`timestamp_utc + intraday_lag_days`), NOT row
  count, so multi-day gaps cannot silently misalign calendar dates.
- Staleness (`source_age_hours > max_source_age_hours`) is handled consistently: stale
  bars mark `onchain_data_available = False` and (when `fail_closed_on_stale=True`) engage
  the fail-closed flag.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from src.utils import parse_timestamp_utc

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class OnchainConfig:
    enabled: bool = False
    fail_closed_on_error: bool = False
    fail_closed_on_stale: bool = False
    provider: str = "defillama"
    stablecoin_prices_url: str = "https://stablecoins.llama.fi/stablecoinprices"
    usdc_key: str = "usd-coin"
    usdt_key: str = "tether"
    cache_path: str = "data/raw/onchain/defillama_stablecoinprices.parquet"
    cache_max_age_hours: int = 24
    request_timeout_sec: int = 30
    intraday_lag_days: int = 1
    max_source_age_hours: float = 48.0
    depeg_delta_log: float = 0.005
    depeg_min_consecutive: int = 1
    divergence_alert_log: float = 0.002


ONCHAIN_COLUMNS = [
    "onchain_usdc_price",
    "onchain_usdt_price",
    "onchain_source_timestamp_utc",
    "onchain_source_age_hours",
    "onchain_usdc_minus_1",
    "onchain_usdt_minus_1",
    "onchain_log_usdc_dev",
    "onchain_log_usdt_dev",
    "onchain_proxy",
    "onchain_divergence",
    "onchain_depeg_flag",
    "onchain_depeg_flag_effective",
    "onchain_data_stale",
    "onchain_divergence_flag",
    "onchain_data_available",
    "onchain_guardrail_fail_closed",
]


def empty_onchain_frame(index: pd.Index, *, fail_closed: bool = False) -> pd.DataFrame:
    fc = bool(fail_closed)
    frame = pd.DataFrame(index=index)
    frame["onchain_usdc_price"] = np.nan
    frame["onchain_usdt_price"] = np.nan
    frame["onchain_source_timestamp_utc"] = pd.NaT
    frame["onchain_source_age_hours"] = np.nan
    frame["onchain_usdc_minus_1"] = np.nan
    frame["onchain_usdt_minus_1"] = np.nan
    frame["onchain_log_usdc_dev"] = np.nan
    frame["onchain_log_usdt_dev"] = np.nan
    frame["onchain_proxy"] = np.nan
    frame["onchain_divergence"] = np.nan
    frame["onchain_depeg_flag"] = fc
    frame["onchain_depeg_flag_effective"] = fc
    frame["onchain_data_stale"] = True
    frame["onchain_divergence_flag"] = False
    frame["onchain_data_available"] = False
    frame["onchain_guardrail_fail_closed"] = fc
    return frame


def fetch_defillama_stablecoin_prices(cfg: OnchainConfig) -> pd.DataFrame:
    """Fetch daily USDC and USDT prices from DefiLlama public API."""
    response = requests.get(cfg.stablecoin_prices_url, timeout=cfg.request_timeout_sec)
    response.raise_for_status()
    payload = response.json()
    if isinstance(payload, list):
        return _daily_prices(payload, cfg)
    raise ValueError("Unexpected DefiLlama payload for stablecoin prices.")


def _daily_prices(payload: list[object], cfg: OnchainConfig) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for point in payload:
        if not isinstance(point, dict):
            continue
        ts = point.get("date")
        prices = point.get("prices", {})
        if ts is None or not isinstance(prices, dict):
            continue
        try:
            ts_int = int(ts)
        except (ValueError, TypeError, OverflowError):
            logger.debug("Skipping a stablecoin quote with an invalid timestamp")
            continue
        if ts_int <= 0:
            continue
        rows.append(
            {
                "timestamp_utc": pd.to_datetime(ts_int, unit="s", utc=True, errors="coerce"),
                "onchain_usdc_price": pd.to_numeric(prices.get(cfg.usdc_key), errors="coerce"),
                "onchain_usdt_price": pd.to_numeric(prices.get(cfg.usdt_key), errors="coerce"),
            }
        )

    columns = ["timestamp_utc", "onchain_usdc_price", "onchain_usdt_price"]
    frame = pd.DataFrame(rows, columns=columns).dropna(subset=["timestamp_utc"])
    frame = frame.sort_values("timestamp_utc").drop_duplicates("timestamp_utc", keep="last")
    return frame.reset_index(drop=True)


def _cache_is_fresh(path: Path, max_age_hours: int) -> bool:
    if not path.exists():
        return False
    modified = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    return datetime.now(timezone.utc) - modified <= timedelta(hours=max_age_hours)


def load_onchain_daily(cfg: OnchainConfig) -> pd.DataFrame:
    """Load DefiLlama daily stablecoin prices with local caching."""
    cache_path = Path(cfg.cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if _cache_is_fresh(cache_path, cfg.cache_max_age_hours):
        try:
            cached = pd.read_parquet(cache_path) if cache_path.suffix == ".parquet" else pd.read_csv(cache_path)
            cached["timestamp_utc"] = parse_timestamp_utc(cached["timestamp_utc"])
            cached["onchain_usdc_price"] = pd.to_numeric(cached["onchain_usdc_price"], errors="coerce")
            cached["onchain_usdt_price"] = pd.to_numeric(cached["onchain_usdt_price"], errors="coerce")
            cached = cached.dropna(subset=["timestamp_utc"]).sort_values("timestamp_utc").reset_index(drop=True)
            if not cached.empty:
                return cached
        except Exception as exc:
            logger.debug("Reading the daily cache failed", exc_info=True)
            warnings.warn(f"Could not read on-chain cache {cache_path}: {exc}", stacklevel=2)

    fresh = fetch_defillama_stablecoin_prices(cfg)
    if fresh.empty:
        return fresh
    if cache_path.suffix == ".parquet":
        fresh.to_parquet(cache_path, index=False, compression="zstd")
    else:
        fresh.to_csv(cache_path, index=False)
    return fresh


def build_onchain_validation_frame(
    *,
    index: pd.DatetimeIndex,
    stablecoin_proxy: pd.Series,
    cfg: OnchainConfig,
    daily_override: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Align daily DefiLlama stablecoin quotes causally via calendar-time lag onto `index`."""
    if not cfg.enabled or index.empty:
        return empty_onchain_frame(index, fail_closed=False)
    if cfg.provider != "defillama":
        raise ValueError(f"Unsupported on-chain provider: {cfg.provider}")

    try:
        daily = daily_override.copy() if daily_override is not None else load_onchain_daily(cfg)
    except Exception as exc:
        logger.debug("Loading daily validation data failed", exc_info=True)
        warnings.warn(f"DefiLlama fetch failed ({exc}); fail_closed={cfg.fail_closed_on_error}", stacklevel=2)
        return empty_onchain_frame(index, fail_closed=cfg.fail_closed_on_error)

    if daily.empty:
        warnings.warn(
            f"DefiLlama returned no usable stablecoin prices; fail_closed={cfg.fail_closed_on_error}", stacklevel=2
        )
        return empty_onchain_frame(index, fail_closed=cfg.fail_closed_on_error)

    daily["timestamp_utc"] = parse_timestamp_utc(daily["timestamp_utc"])
    daily = daily.dropna(subset=["timestamp_utc"]).sort_values("timestamp_utc").drop_duplicates("timestamp_utc", keep="last")

    # Compute native-cadence depeg flag BEFORE calendar lag and intraday forward-fill
    usdc_d = pd.to_numeric(daily["onchain_usdc_price"], errors="coerce").astype(float)
    usdt_d = pd.to_numeric(daily["onchain_usdt_price"], errors="coerce").astype(float)
    valid_d = usdc_d.gt(0.0) & usdt_d.gt(0.0)
    proxy_d = pd.Series(np.nan, index=daily.index, dtype=float)
    proxy_d.loc[valid_d] = np.log(usdt_d.loc[valid_d]) - np.log(usdc_d.loc[valid_d])

    min_consec = max(1, int(cfg.depeg_min_consecutive))
    excursion_d = proxy_d.abs().ge(float(cfg.depeg_delta_log))
    depeg_d = excursion_d.rolling(min_consec, min_periods=min_consec).sum().ge(min_consec).fillna(False)

    # Calendar-time availability timestamp: observation at T becomes causally usable at T + lag_days
    lag_td = pd.Timedelta(days=max(0, int(cfg.intraday_lag_days)))
    source_table = pd.DataFrame(
        {
            "available_at_utc": pd.DatetimeIndex(daily["timestamp_utc"]) + lag_td,
            "onchain_source_timestamp_utc": pd.DatetimeIndex(daily["timestamp_utc"]),
            "onchain_usdc_price": usdc_d.to_numpy(dtype=float),
            "onchain_usdt_price": usdt_d.to_numpy(dtype=float),
            "onchain_proxy": proxy_d.to_numpy(dtype=float),
            "onchain_depeg_flag": depeg_d.to_numpy(dtype=bool),
        }
    ).sort_values("available_at_utc")

    target = pd.DataFrame({"timestamp_utc": pd.DatetimeIndex(index)})
    aligned = pd.merge_asof(
        target,
        source_table,
        left_on="timestamp_utc",
        right_on="available_at_utc",
        direction="backward",
    ).set_index("timestamp_utc")

    source_ts = aligned["onchain_source_timestamp_utc"]
    age_hours = (pd.Series(aligned.index, index=aligned.index) - source_ts).dt.total_seconds().div(3600.0)
    age_hours = age_hours.where(age_hours >= 0.0)

    stale_limit = max(0.0, float(cfg.max_source_age_hours))
    data_stale = (source_ts.isna() | age_hours.gt(stale_limit)).fillna(True)
    proxy = pd.to_numeric(aligned["onchain_proxy"], errors="coerce")
    data_available = proxy.notna() & (~data_stale)

    usdc = pd.to_numeric(aligned["onchain_usdc_price"], errors="coerce")
    usdt = pd.to_numeric(aligned["onchain_usdt_price"], errors="coerce")
    log_usdc = pd.Series(np.nan, index=aligned.index, dtype=float)
    log_usdt = pd.Series(np.nan, index=aligned.index, dtype=float)
    log_usdc.loc[usdc.gt(0.0)] = np.log(usdc.loc[usdc.gt(0.0)])
    log_usdt.loc[usdt.gt(0.0)] = np.log(usdt.loc[usdt.gt(0.0)])

    depeg_raw = aligned["onchain_depeg_flag"].fillna(False).astype(bool)
    fail_closed_active = data_stale & bool(cfg.fail_closed_on_stale)
    depeg_effective = (depeg_raw & data_available) | fail_closed_active

    divergence = pd.to_numeric(stablecoin_proxy.reindex(aligned.index), errors="coerce") - proxy
    divergence_flag = (divergence.abs().ge(float(cfg.divergence_alert_log)) & data_available).fillna(False)

    out = pd.DataFrame(
        {
            "onchain_usdc_price": usdc,
            "onchain_usdt_price": usdt,
            "onchain_source_timestamp_utc": source_ts,
            "onchain_source_age_hours": age_hours,
            "onchain_usdc_minus_1": usdc - 1.0,
            "onchain_usdt_minus_1": usdt - 1.0,
            "onchain_log_usdc_dev": log_usdc,
            "onchain_log_usdt_dev": log_usdt,
            "onchain_proxy": proxy,
            "onchain_divergence": divergence,
            "onchain_depeg_flag": depeg_raw,
            "onchain_depeg_flag_effective": depeg_effective,
            "onchain_data_stale": data_stale,
            "onchain_divergence_flag": divergence_flag,
            "onchain_data_available": data_available,
            "onchain_guardrail_fail_closed": fail_closed_active,
        },
        index=aligned.index,
    )
    return out[ONCHAIN_COLUMNS]
