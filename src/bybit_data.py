"""Bybit public historical kline downloader with raw caching, retries, and bar-close alignment.

Primarily used for the March 2023 SVB USDC depeg episode on Bybit Spot (`BTC`, `ETH`, `SOL`
against `USDC` and `USDT`), since Binance USD-M USDC perpetuals launched in January 2024.
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Sequence
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.data_ingest import IngestConfig, build_wide_prices_panel
from src.utils import (
    SUPPORTED_QUOTES,
    align_open_to_close_timestamp,
    iter_dates,
    parse_iso_date,
    parse_timestamp_utc,
    utc_now_iso,
    write_json,
    write_parquet,
)

logger = logging.getLogger(__name__)

BYBIT_KLINE_ENDPOINT = "https://api.bybit.com/v5/market/kline"
DEFAULT_BYBIT_SPOT_ASSETS = ("BTC", "ETH", "SOL")


def bybit_interval_to_ms(interval: str) -> int:
    if interval.isdigit():
        return int(interval) * 60_000
    mapping = {"D": 24 * 60 * 60 * 1000, "W": 7 * 24 * 60 * 60 * 1000}
    if interval in mapping:
        return mapping[interval]
    raise ValueError(f"Unsupported Bybit interval: {interval!r}")


def bybit_interval_to_freq(interval: str) -> str:
    if interval.isdigit():
        return f"{int(interval)}min"
    if interval == "D":
        return "1D"
    raise ValueError(f"Unsupported Bybit interval: {interval!r}")


def _fetch_kline_chunk(
    session: requests.Session,
    *,
    category: str,
    symbol: str,
    interval: str,
    start_ms: int,
    end_ms: int,
    limit: int = 1000,
    timeout: int = 30,
    max_retries: int = 4,
) -> list[list[str]]:
    params = {
        "category": category,
        "symbol": symbol,
        "interval": interval,
        "start": str(start_ms),
        "end": str(end_ms),
        "limit": str(limit),
    }
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = session.get(BYBIT_KLINE_ENDPOINT, params=params, timeout=timeout)
            if resp.status_code in {429, 500, 502, 503, 504}:
                raise requests.HTTPError(f"Transient HTTP {resp.status_code}", response=resp)
            resp.raise_for_status()
            payload = resp.json()
            if payload.get("retCode") != 0:
                raise RuntimeError(f"Bybit API error for {symbol}: {payload.get('retCode')} {payload.get('retMsg')}")
            return payload.get("result", {}).get("list", []) or []
        except Exception as exc:
            logger.debug("Kline request failed for %s on attempt %d", symbol, attempt + 1, exc_info=True)
            last_exc = exc
            if attempt < max_retries - 1:
                time.sleep(1.0 * (2**attempt))
    raise RuntimeError(f"Bybit kline fetch failed for {symbol} [{start_ms}, {end_ms}]: {last_exc}") from last_exc


def fetch_bybit_symbol_day_cached(
    session: requests.Session,
    *,
    category: str,
    symbol: str,
    day: date,
    interval: str = "1",
    raw_root: Path = Path("data/raw/bybit"),
    force: bool = False,
) -> pd.DataFrame:
    """Fetch a single UTC day of Bybit klines (bar-close aligned) with daily parquet caching."""
    cache_path = raw_root / category / symbol / f"interval_{interval}" / f"{symbol}-{interval}m-{day.isoformat()}.parquet"
    if (not force) and cache_path.exists() and cache_path.stat().st_size > 0:
        cached = pd.read_parquet(cache_path)
        cached["timestamp_utc"] = parse_timestamp_utc(cached["timestamp_utc"])
        return cached

    start_dt = datetime.combine(day, datetime.min.time(), tzinfo=timezone.utc)
    end_excl_dt = start_dt + timedelta(days=1)
    start_ms = int(start_dt.timestamp() * 1000)
    end_excl_ms = int(end_excl_dt.timestamp() * 1000)
    interval_ms = bybit_interval_to_ms(interval)
    chunk_span_ms = interval_ms * 1000

    rows: list[list[str]] = []
    cursor = start_ms
    while cursor < end_excl_ms:
        chunk_end = min(cursor + chunk_span_ms - interval_ms, end_excl_ms - interval_ms)
        chunk = _fetch_kline_chunk(
            session,
            category=category,
            symbol=symbol,
            interval=interval,
            start_ms=cursor,
            end_ms=chunk_end,
            limit=1000,
        )
        rows.extend(chunk)
        cursor = chunk_end + interval_ms

    if not rows:
        return pd.DataFrame(columns=["timestamp_utc", "open", "high", "low", "close", "volume", "quote_volume"])

    raw = pd.DataFrame(rows, columns=["start_ms", "open", "high", "low", "close", "volume", "quote_volume"])
    open_ts = parse_timestamp_utc(raw["start_ms"])
    close_ts = align_open_to_close_timestamp(open_ts, bybit_interval_to_freq(interval))

    out = pd.DataFrame(
        {
            "timestamp_utc": close_ts,
            "open": pd.to_numeric(raw["open"], errors="coerce"),
            "high": pd.to_numeric(raw["high"], errors="coerce"),
            "low": pd.to_numeric(raw["low"], errors="coerce"),
            "close": pd.to_numeric(raw["close"], errors="coerce"),
            "volume": pd.to_numeric(raw["volume"], errors="coerce"),
            "quote_volume": pd.to_numeric(raw["quote_volume"], errors="coerce"),
        }
    )
    out = out.dropna(subset=["timestamp_utc", "close"]).sort_values("timestamp_utc").drop_duplicates("timestamp_utc", keep="last").reset_index(drop=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cache_path, index=False, compression="zstd")
    return out


def build_bybit_spot_dataset(
    *,
    dataset_id: str,
    start: date,
    end: date,
    bar_freq: str = "1min",
    assets: Sequence[str] = DEFAULT_BYBIT_SPOT_ASSETS,
    raw_root: Path = Path("data/raw/bybit"),
    processed_root: Path = Path("data/processed"),
    ffill_limit: int = 2,
    force: bool = False,
    export_fixture_5m_path: Path | None = None,
    export_fixture_5m_meta_path: Path | None = None,
    fixture_start: date | None = None,
    fixture_end: date | None = None,
) -> Path:
    """Download Bybit Spot 1m klines and build a uniform bar-close dataset (+ optional 5m fixture)."""
    assets_list = [str(a).upper() for a in assets]
    symbols = [f"{a}{q}" for a in assets_list for q in SUPPORTED_QUOTES]
    days = iter_dates(start, end)

    print(f"[bybit] {dataset_id}: fetching/checking {len(symbols)} symbols x {len(days)} days...")
    symbol_frames: dict[str, pd.DataFrame] = {}
    with requests.Session() as session:
        session.headers["User-Agent"] = "Mozilla/5.0"
        for sym in symbols:
            day_parts: list[pd.DataFrame] = []
            for d in days:
                part = fetch_bybit_symbol_day_cached(
                    session,
                    category="spot",
                    symbol=sym,
                    day=d,
                    interval="1",
                    raw_root=raw_root,
                    force=force,
                )
                if not part.empty:
                    day_parts.append(part)
            if not day_parts:
                raise RuntimeError(f"No Bybit spot data returned for {sym} across {start}..{end}.")
            symbol_frames[sym] = pd.concat(day_parts, ignore_index=True)

    ingest_cfg = IngestConfig(bar_freq=bar_freq, ffill_limit=ffill_limit)
    prices, missing_ratios = build_wide_prices_panel(
        symbol_frames,
        start=start,
        end=end,
        cfg=ingest_cfg,
        symbol_order=symbols,
    )

    out_dir = processed_root / dataset_id
    out_dir.mkdir(parents=True, exist_ok=True)
    write_parquet(prices, out_dir / "prices.parquet")

    metadata: dict[str, Any] = {
        "dataset_id": dataset_id,
        "venue": "bybit",
        "market_type": "spot",
        "bar_freq": bar_freq,
        "timestamp_alignment": "bar_close_utc",
        "price_source": "spot_klines",
        "start_utc": prices.index[0].isoformat(),
        "end_utc": prices.index[-1].isoformat(),
        "date_range_inclusive": [start.isoformat(), end.isoformat()],
        "assets": assets_list,
        "quotes": list(SUPPORTED_QUOTES),
        "has_funding": False,
        "has_usdcusdt_spot": False,
        "has_liquidity": False,
        "row_count": int(prices.shape[0]),
        "column_count": int(prices.shape[1]),
        "missing_bar_ratios": missing_ratios,
        "generated_utc": utc_now_iso(),
        "source_urls": [f"{BYBIT_KLINE_ENDPOINT}?category=spot&symbol={sym}&interval=1" for sym in symbols],
    }
    write_json(metadata, out_dir / "metadata.json")
    print(f"[bybit] {dataset_id}: wrote {out_dir} (rows={prices.shape[0]}, cols={prices.shape[1]})")

    if export_fixture_5m_path is not None:
        fix_start = fixture_start or start
        fix_end = fixture_end or end
        fix_cfg = IngestConfig(bar_freq="5min", ffill_limit=ffill_limit)
        fix_prices, fix_missing = build_wide_prices_panel(
            symbol_frames,
            start=fix_start,
            end=fix_end,
            cfg=fix_cfg,
            symbol_order=symbols,
        )
        # Keep exact float64 OHLC prices; round noisy volume/quote_volume decimals for compact zstd size (<150 KB).
        fix_compact = fix_prices.copy()
        for col in fix_compact.columns:
            if col.endswith("_quote_volume"):
                fix_compact[col] = fix_compact[col].round(0)
            elif col.endswith("_volume"):
                fix_compact[col] = fix_compact[col].round(2)
        export_fixture_5m_path.parent.mkdir(parents=True, exist_ok=True)
        fix_compact.to_parquet(export_fixture_5m_path, compression="zstd", compression_level=19)
        fix_size_kb = export_fixture_5m_path.stat().st_size / 1024.0
        fix_meta = dict(metadata)
        fix_meta.update(
            {
                "dataset_id": export_fixture_5m_path.stem,
                "bar_freq": "5min",
                "start_utc": fix_compact.index[0].isoformat(),
                "end_utc": fix_compact.index[-1].isoformat(),
                "date_range_inclusive": [fix_start.isoformat(), fix_end.isoformat()],
                "row_count": int(fix_compact.shape[0]),
                "missing_bar_ratios": fix_missing,
                "fixture_file_kb": round(fix_size_kb, 2),
                "compression_note": "Lossless float64 OHLC prices; volumes rounded (2 dec base, 0 dec quote) with zstd-19.",
            }
        )
        meta_path = export_fixture_5m_meta_path or export_fixture_5m_path.with_name(
            f"{export_fixture_5m_path.stem}_metadata.json"
        )
        write_json(fix_meta, meta_path)
        print(f"[bybit] exported 5m fixture {export_fixture_5m_path} ({fix_size_kb:.1f} KB, rows={fix_compact.shape[0]})")

    return out_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download Bybit Spot klines and build uniform bar-close dataset.")
    parser.add_argument("--dataset-id", required=True, help="Output dataset id under processed-root.")
    parser.add_argument("--start", required=True, help="Inclusive start date YYYY-MM-DD.")
    parser.add_argument("--end", required=True, help="Inclusive end date YYYY-MM-DD.")
    parser.add_argument("--bar-freq", default="1min", help="Target uniform bar frequency.")
    parser.add_argument("--assets", nargs="+", default=list(DEFAULT_BYBIT_SPOT_ASSETS), help="Assets to fetch.")
    parser.add_argument("--raw-root", default="data/raw/bybit", help="Local raw cache root.")
    parser.add_argument("--processed-root", default="data/processed", help="Processed dataset output root.")
    parser.add_argument("--force", action="store_true", help="Force re-downloading cached days.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_bybit_spot_dataset(
        dataset_id=args.dataset_id,
        start=parse_iso_date(args.start),
        end=parse_iso_date(args.end),
        bar_freq=args.bar_freq,
        assets=args.assets,
        raw_root=Path(args.raw_root),
        processed_root=Path(args.processed_root),
        force=bool(args.force),
    )


if __name__ == "__main__":
    main()
