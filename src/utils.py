"""Shared utilities for timestamp parsing and writing datasets."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

SUPPORTED_QUOTES = ("USDC", "USDT")
DEFAULT_ASSETS = ("BTC", "ETH", "SOL", "BNB")
OHLCV_FIELDS = ("open", "high", "low", "close", "volume", "quote_volume")


def parse_iso_date(value: str | date) -> date:
    """Parse an ISO YYYY-MM-DD date string or pass through a date object."""
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    return datetime.strptime(str(value).strip(), "%Y-%m-%d").date()


def iter_dates(start: date, end: date) -> list[date]:
    """Return inclusive list of dates from start to end."""
    if end < start:
        raise ValueError(f"end date ({end}) must be >= start date ({start})")
    out: list[date] = []
    cur = start
    while cur <= end:
        out.append(cur)
        cur += timedelta(days=1)
    return out


def iter_months(start: date, end: date) -> list[tuple[int, int]]:
    """Return inclusive list of (year, month) tuples covering [start, end]."""
    if end < start:
        raise ValueError(f"end date ({end}) must be >= start date ({start})")
    out: list[tuple[int, int]] = []
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        out.append((y, m))
        if m == 12:
            y, m = y + 1, 1
        else:
            m += 1
    return out


def parse_timestamp_utc(values: pd.Series | Sequence[object]) -> pd.Series:
    """Parse mixed string / epoch (s, ms, us, ns) timestamps into UTC datetime64[ns, UTC].

    Correctly distinguishes 10-digit seconds, 13-digit milliseconds, 16-digit microseconds
    (used by Binance spot klines starting 2025-01-01), and 19-digit nanoseconds.
    """
    raw = pd.Series(values, copy=False)
    if raw.empty:
        return pd.Series(dtype="datetime64[ns, UTC]", index=raw.index)

    if isinstance(raw.dtype, pd.DatetimeTZDtype):
        return raw.dt.tz_convert("UTC")
    if pd.api.types.is_datetime64_any_dtype(raw.dtype):
        return raw.dt.tz_localize("UTC")

    numeric = pd.to_numeric(raw, errors="coerce")
    numeric_mask = numeric.notna()

    if not bool(numeric_mask.any()):
        return pd.to_datetime(raw, utc=True, errors="coerce")

    out = pd.Series(pd.NaT, index=raw.index, dtype="datetime64[ns, UTC]")
    abs_num = numeric.abs()
    ns_mask = numeric_mask & abs_num.ge(1e17)
    us_mask = numeric_mask & abs_num.ge(1e14) & abs_num.lt(1e17)
    ms_mask = numeric_mask & abs_num.ge(1e11) & abs_num.lt(1e14)
    sec_mask = numeric_mask & abs_num.ge(1e9) & abs_num.lt(1e11)

    if bool(ns_mask.any()):
        out.loc[ns_mask] = pd.to_datetime(numeric.loc[ns_mask], unit="ns", utc=True, errors="coerce")
    if bool(us_mask.any()):
        out.loc[us_mask] = pd.to_datetime(numeric.loc[us_mask], unit="us", utc=True, errors="coerce")
    if bool(ms_mask.any()):
        out.loc[ms_mask] = pd.to_datetime(numeric.loc[ms_mask], unit="ms", utc=True, errors="coerce")
    if bool(sec_mask.any()):
        out.loc[sec_mask] = pd.to_datetime(numeric.loc[sec_mask], unit="s", utc=True, errors="coerce")

    other_mask = ~numeric_mask | ~(ns_mask | us_mask | ms_mask | sec_mask)
    if bool(other_mask.any()):
        out.loc[other_mask] = pd.to_datetime(raw.loc[other_mask].astype("string"), utc=True, errors="coerce")
    return out


def align_open_to_close_timestamp(open_ts: pd.Series | pd.DatetimeIndex, bar_freq: str) -> pd.DatetimeIndex:
    """Shift bar open timestamps forward by exactly one bar duration to bar close time."""
    delta = pd.to_timedelta(bar_freq)
    if delta <= pd.Timedelta(0):
        raise ValueError(f"bar_freq must be positive, got {bar_freq!r}")
    idx = pd.DatetimeIndex(parse_timestamp_utc(pd.Series(open_ts)))
    return idx + delta


def write_parquet(frame: pd.DataFrame, path: str | Path, *, compression: str = "zstd") -> Path:
    """Write a DataFrame to parquet (creating parent directories)."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(dest, compression=compression)
    return dest


def write_json(payload: dict[str, Any], path: str | Path) -> Path:
    """Write formatted JSON metadata."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=False)
        handle.write("\n")
    return dest


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
