"""Binance public historical market data downloader and dataset builder.

Fetches tradeable OHLCV `klines` (never untradeable `markPriceKlines`), real 8h
`fundingRate` settlements, Binance spot `USDCUSDT` 1m klines, and optional 30-second
±1% `bookDepth` liquidity telemetry from `https://data.binance.vision/`.
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
import pandas as pd
import requests

from src.data_ingest import (
    IngestConfig,
    build_uniform_close_grid,
    build_wide_prices_panel,
)
from src.utils import (
    DEFAULT_ASSETS,
    SUPPORTED_QUOTES,
    align_open_to_close_timestamp,
    iter_dates,
    iter_months,
    parse_iso_date,
    parse_timestamp_utc,
    utc_now_iso,
    write_json,
    write_parquet,
)

logger = logging.getLogger(__name__)

BINANCE_VISION_BASE = "https://data.binance.vision/data"

BINANCE_KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "number_of_trades",
    "taker_buy_base_volume",
    "taker_buy_quote_volume",
    "ignore",
]


def build_kline_url(
    symbol: str,
    interval: str,
    *,
    market: str,
    day: date | None = None,
    year_month: tuple[int, int] | None = None,
) -> str:
    """Build Binance Vision URL for daily or monthly trade `klines`."""
    if (day is None) == (year_month is None):
        raise ValueError("Specify exactly one of `day` or `year_month`.")
    if market == "futures":
        prefix = "futures/um"
    elif market == "spot":
        prefix = "spot"
    else:
        raise ValueError(f"Unsupported market {market!r}; expected 'futures' or 'spot'.")

    if day is not None:
        token = day.strftime("%Y-%m-%d")
        cadence = "daily"
    else:
        y, m = year_month  # type: ignore[misc]
        token = f"{y:04d}-{m:02d}"
        cadence = "monthly"

    return f"{BINANCE_VISION_BASE}/{prefix}/{cadence}/klines/{symbol}/{interval}/{symbol}-{interval}-{token}.zip"


def build_funding_url(symbol: str, year: int, month: int) -> str:
    """Build Binance Vision URL for monthly USD-M perpetual funding rates."""
    token = f"{year:04d}-{month:02d}"
    return f"{BINANCE_VISION_BASE}/futures/um/monthly/fundingRate/{symbol}/{symbol}-fundingRate-{token}.zip"


def build_bookdepth_url(symbol: str, day: date) -> str:
    """Build Binance Vision URL for daily 30s ±1%..±5% bookDepth telemetry."""
    token = day.strftime("%Y-%m-%d")
    return f"{BINANCE_VISION_BASE}/futures/um/daily/bookDepth/{symbol}/{symbol}-bookDepth-{token}.zip"


def download_file_cached(
    url: str,
    destination: Path,
    *,
    force: bool = False,
    timeout: int = 45,
    max_retries: int = 3,
) -> tuple[Path, bool]:
    """Download a file atomically with retries, skipping if already cached.

    Returns `(destination, downloaded_now)`.
    """
    if (not force) and destination.exists() and destination.stat().st_size > 0:
        return destination, False

    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".part")
    last_exc: Exception | None = None

    for attempt in range(max_retries):
        try:
            with requests.get(
                url,
                timeout=timeout,
                stream=True,
                headers={"User-Agent": "Mozilla/5.0"},
            ) as resp:
                if resp.status_code == 404:
                    resp.raise_for_status()
                if resp.status_code in {429, 500, 502, 503, 504}:
                    raise requests.HTTPError(f"Transient HTTP {resp.status_code} for {url}", response=resp)
                resp.raise_for_status()
                with tmp_path.open("wb") as handle:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            handle.write(chunk)
            tmp_path.replace(destination)
            return destination, True
        except requests.HTTPError as exc:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if exc.response is not None and exc.response.status_code == 404:
                raise
            last_exc = exc
        except Exception as exc:
            logger.debug("Download attempt %d failed for %s", attempt + 1, destination.name, exc_info=True)
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            last_exc = exc

        if attempt < max_retries - 1:
            time.sleep(1.5 * (2**attempt))

    raise RuntimeError(f"Failed downloading {url} after {max_retries} attempts: {last_exc}") from last_exc


def load_kline_zip(path: Path, *, native_bar_freq: str = "1min") -> pd.DataFrame:
    """Parse a Binance Vision kline zip into bar-close-aligned OHLCV columns.

    Uses `parse_timestamp_utc` so both 13-digit ms (<=2024) and 16-digit us (2025+ spot)
    parse without NaT data loss.
    """
    with ZipFile(path) as archive:
        names = [n for n in archive.namelist() if not n.endswith("/")]
        if not names:
            raise ValueError(f"Empty zip archive: {path}")
        with archive.open(names[0]) as handle:
            df = pd.read_csv(handle, header=None)

    if df.empty:
        return pd.DataFrame(columns=["timestamp_utc", "open", "high", "low", "close", "volume", "quote_volume"])

    # Detect optional header row
    if str(df.iloc[0, 0]).strip().lower().startswith("open"):
        df = df.iloc[1:].reset_index(drop=True)

    if df.shape[1] < 8:
        raise ValueError(f"Unexpected Binance kline layout ({df.shape[1]} cols) in {path.name}")

    df = df.iloc[:, : len(BINANCE_KLINE_COLUMNS)].copy()
    df.columns = BINANCE_KLINE_COLUMNS[: df.shape[1]]

    open_ts = parse_timestamp_utc(df["open_time"])
    close_ts = align_open_to_close_timestamp(open_ts, native_bar_freq)

    out = pd.DataFrame(
        {
            "timestamp_utc": close_ts,
            "open": pd.to_numeric(df["open"], errors="coerce"),
            "high": pd.to_numeric(df["high"], errors="coerce"),
            "low": pd.to_numeric(df["low"], errors="coerce"),
            "close": pd.to_numeric(df["close"], errors="coerce"),
            "volume": pd.to_numeric(df["volume"], errors="coerce"),
            "quote_volume": pd.to_numeric(df["quote_volume"], errors="coerce"),
        }
    )
    return out.dropna(subset=["timestamp_utc", "close"]).reset_index(drop=True)


def load_funding_zip(path: Path) -> pd.DataFrame:
    """Parse a Binance Vision monthly fundingRate zip and snap calc_time to exact settlement hour."""
    with ZipFile(path) as archive:
        names = [n for n in archive.namelist() if not n.endswith("/")]
        if not names:
            raise ValueError(f"Empty zip archive: {path}")
        with archive.open(names[0]) as handle:
            df = pd.read_csv(handle)

    if df.empty:
        return pd.DataFrame(columns=["timestamp_utc", "funding_rate"])

    cols = {str(c).strip().lower(): str(c) for c in df.columns}
    ts_col = cols.get("calc_time") or cols.get("funding_time") or next(iter(df.columns))
    rate_col = cols.get("last_funding_rate") or cols.get("funding_rate") or list(df.columns)[-1]

    ts = parse_timestamp_utc(df[ts_col])
    # Binance calc_time can drift by a few ms (e.g., 00:00:00.003); snap within ±60s of exact hour.
    rounded = ts.dt.round("h")
    near_hour = (ts - rounded).abs() <= pd.Timedelta(seconds=60)
    snapped = ts.where(~near_hour, rounded)

    out = pd.DataFrame(
        {
            "timestamp_utc": snapped,
            "funding_rate": pd.to_numeric(df[rate_col], errors="coerce"),
        }
    )
    out = out.dropna(subset=["timestamp_utc", "funding_rate"])
    out = out.sort_values("timestamp_utc").drop_duplicates("timestamp_utc", keep="last")
    return out.reset_index(drop=True)


def load_bookdepth_zip(path: Path) -> pd.DataFrame:
    """Parse a Binance Vision daily bookDepth zip into 30s ±1% depth telemetry.

    NOTE: Binance `bookDepth` provides 10 coarse percentage bands (±1%..±5%) at ~30s cadence.
    This is ±1% depth-band liquidity telemetry, NOT tick-level L2 orderbook data.
    """
    with ZipFile(path) as archive:
        names = [n for n in archive.namelist() if not n.endswith("/")]
        if not names:
            raise ValueError(f"Empty zip archive: {path}")
        with archive.open(names[0]) as handle:
            df = pd.read_csv(handle)

    if df.empty:
        return pd.DataFrame(columns=["timestamp_utc", "bid_1pct_usd", "ask_1pct_usd", "depth_1pct_usd"])

    cols = {str(c).strip().lower(): str(c) for c in df.columns}
    ts_col = cols.get("timestamp") or next(iter(df.columns))
    pct_col = cols.get("percentage") or list(df.columns)[1]
    notional_col = cols.get("notional") or list(df.columns)[3]

    local = pd.DataFrame(
        {
            "timestamp_utc": pd.to_datetime(df[ts_col], utc=True, errors="coerce"),
            "percentage": pd.to_numeric(df[pct_col], errors="coerce"),
            "notional": pd.to_numeric(df[notional_col], errors="coerce"),
        }
    ).dropna()
    local = local[local["percentage"].abs().eq(1.0)].copy()
    if local.empty:
        return pd.DataFrame(columns=["timestamp_utc", "bid_1pct_usd", "ask_1pct_usd", "depth_1pct_usd"])

    local["side"] = np.where(local["percentage"] < 0, "bid_1pct_usd", "ask_1pct_usd")
    piv = local.pivot_table(index="timestamp_utc", columns="side", values="notional", aggfunc="last")
    for col in ("bid_1pct_usd", "ask_1pct_usd"):
        if col not in piv.columns:
            piv[col] = np.nan
    piv = piv[["bid_1pct_usd", "ask_1pct_usd"]].sort_index()
    piv["depth_1pct_usd"] = piv["bid_1pct_usd"] + piv["ask_1pct_usd"]
    return piv.reset_index()


def sanitize_depth_series_causal(
    series: pd.Series,
    *,
    window_snapshots: int = 60,
    min_periods: int = 5,
    min_ratio_to_median: float = 0.05,
    max_ratio_to_median: float = 20.0,
) -> tuple[pd.Series, int]:
    """Filter extreme single-snapshot Binance bookDepth glitches strictly causally.

    Catches artifacts such as the 2024-03-12 12:31:31 BTCUSDT snapshot where -1% depth
    momentarily reported $2,612 vs a $109M median (40,000x collapse).

    Uses ONLY lagged snapshots (`shift(1)`) to compute the reference rolling median and
    forward-fills flagged snapshots from prior valid values.
    """
    vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    n = vals.shape[0]
    cleaned = vals.copy()
    glitches = 0
    history: list[float] = []

    for i in range(n):
        v = vals[i]
        is_bad = (not np.isfinite(v)) or (v <= 0.0)
        if (not is_bad) and len(history) >= min_periods:
            recent = history[-window_snapshots:]
            med = float(np.median(recent))
            if med > 0.0 and (v < min_ratio_to_median * med or v > max_ratio_to_median * med):
                is_bad = True

        if is_bad:
            if np.isfinite(v):
                glitches += 1
            cleaned[i] = history[-1] if history else np.nan
        else:
            history.append(v)
            cleaned[i] = v

    return pd.Series(cleaned, index=series.index, name=series.name, dtype=float), glitches


def _download_batch(
    tasks: list[tuple[str, Path]],
    *,
    force: bool,
    max_workers: int = 8,
) -> dict[str, Path]:
    """Download a batch of (url, destination) pairs concurrently."""
    resolved: dict[str, Path] = {}
    errors: list[tuple[str, Exception]] = []
    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        futures = {
            pool.submit(download_file_cached, url, dest, force=force): (url, dest)
            for url, dest in tasks
        }
        for fut in as_completed(futures):
            url, dest = futures[fut]
            try:
                path, _ = fut.result()
                resolved[url] = path
            except Exception as exc:
                logger.debug("Batch download failed for %s", dest.name, exc_info=True)
                errors.append((url, exc))
    if errors:
        sample = "; ".join(f"{u} ({e})" for u, e in errors[:5])
        raise RuntimeError(f"{len(errors)}/{len(tasks)} Binance downloads failed: {sample}")
    return resolved


def _use_monthly_cadence(start: date, end: date, cadence: str) -> bool:
    mode = str(cadence).strip().lower()
    if mode == "monthly":
        return True
    if mode == "daily":
        return False
    if mode != "auto":
        raise ValueError(f"Unsupported cadence {cadence!r}; expected 'auto', 'monthly', or 'daily'.")
    return (end - start).days >= 14


def build_binance_usdm_dataset(
    *,
    dataset_id: str,
    start: date,
    end: date,
    bar_freq: str = "5min",
    assets: Sequence[str] = DEFAULT_ASSETS,
    include_usdcusdt_spot: bool = True,
    include_funding: bool = True,
    include_bookdepth: bool = False,
    cadence: str = "auto",
    raw_root: Path = Path("data/raw/binance"),
    processed_root: Path = Path("data/processed"),
    ffill_limit: int = 2,
    force: bool = False,
    max_workers: int = 8,
) -> Path:
    """Download real Binance USD-M perp trade klines + funding + USDCUSDT spot + optional bookDepth."""
    assets_list = [str(a).upper() for a in assets]
    perp_symbols = [f"{a}{q}" for a in assets_list for q in SUPPORTED_QUOTES]
    use_monthly = _use_monthly_cadence(start, end, cadence)
    months = iter_months(start, end)
    days = iter_dates(start, end)

    download_tasks: list[tuple[str, Path]] = []
    symbol_kline_urls: dict[str, list[str]] = {}
    source_urls: list[str] = []

    # 1. Perpetual 1m trade klines
    for sym in perp_symbols:
        urls_for_sym: list[str] = []
        if use_monthly:
            for y, m in months:
                url = build_kline_url(sym, "1m", market="futures", year_month=(y, m))
                dest = raw_root / "futures" / "klines" / "monthly" / sym / f"{sym}-1m-{y:04d}-{m:02d}.zip"
                download_tasks.append((url, dest))
                urls_for_sym.append(url)
        else:
            for d in days:
                url = build_kline_url(sym, "1m", market="futures", day=d)
                dest = raw_root / "futures" / "klines" / "daily" / sym / f"{sym}-1m-{d.isoformat()}.zip"
                download_tasks.append((url, dest))
                urls_for_sym.append(url)
        symbol_kline_urls[sym] = urls_for_sym

    # 2. Spot USDCUSDT 1m klines (real-time intraday stablecoin reference)
    if include_usdcusdt_spot:
        urls_usdcusdt: list[str] = []
        if use_monthly:
            for y, m in months:
                url = build_kline_url("USDCUSDT", "1m", market="spot", year_month=(y, m))
                dest = raw_root / "spot" / "klines" / "monthly" / "USDCUSDT" / f"USDCUSDT-1m-{y:04d}-{m:02d}.zip"
                download_tasks.append((url, dest))
                urls_usdcusdt.append(url)
        else:
            for d in days:
                url = build_kline_url("USDCUSDT", "1m", market="spot", day=d)
                dest = raw_root / "spot" / "klines" / "daily" / "USDCUSDT" / f"USDCUSDT-1m-{d.isoformat()}.zip"
                download_tasks.append((url, dest))
                urls_usdcusdt.append(url)
        symbol_kline_urls["USDCUSDT"] = urls_usdcusdt

    # 3. Monthly 8h funding rates (include end + 1 day so closing 00:00 UTC settlement is captured)
    funding_months = iter_months(start, end + timedelta(days=1))
    funding_urls: dict[str, list[str]] = {}
    if include_funding:
        for sym in perp_symbols:
            f_urls: list[str] = []
            for y, m in funding_months:
                url = build_funding_url(sym, y, m)
                dest = raw_root / "futures" / "fundingRate" / sym / f"{sym}-fundingRate-{y:04d}-{m:02d}.zip"
                download_tasks.append((url, dest))
                f_urls.append(url)
            funding_urls[sym] = f_urls

    # 4. Daily 30s ±1% bookDepth telemetry (optional, for high-res stress episodes)
    depth_urls: dict[str, list[str]] = {}
    if include_bookdepth:
        for sym in perp_symbols:
            d_urls: list[str] = []
            for d in days:
                url = build_bookdepth_url(sym, d)
                dest = raw_root / "futures" / "bookDepth" / sym / f"{sym}-bookDepth-{d.isoformat()}.zip"
                download_tasks.append((url, dest))
                d_urls.append(url)
            depth_urls[sym] = d_urls

    print(f"[binance] {dataset_id}: fetching/checking {len(download_tasks)} archives...")
    downloaded_map = _download_batch(download_tasks, force=force, max_workers=max_workers)
    source_urls = sorted(downloaded_map.keys())

    # Assemble OHLCV wide panel on uniform bar-close grid
    symbol_frames: dict[str, pd.DataFrame] = {}
    ordered_syms = list(perp_symbols) + (["USDCUSDT"] if include_usdcusdt_spot else [])
    for sym in ordered_syms:
        parts = [load_kline_zip(downloaded_map[u], native_bar_freq="1min") for u in symbol_kline_urls[sym]]
        symbol_frames[sym] = pd.concat(parts, ignore_index=True)

    ingest_cfg = IngestConfig(bar_freq=bar_freq, ffill_limit=ffill_limit)
    prices, missing_ratios = build_wide_prices_panel(
        symbol_frames,
        start=start,
        end=end,
        cfg=ingest_cfg,
        symbol_order=ordered_syms,
    )

    out_dir = processed_root / dataset_id
    out_dir.mkdir(parents=True, exist_ok=True)
    write_parquet(prices, out_dir / "prices.parquet")

    # Assemble funding.parquet aligned to exact 8h settlement timestamps within [start_close, end_close]
    start_ts = prices.index[0]
    end_ts = prices.index[-1]
    has_funding_written = False
    if include_funding:
        funding_series: dict[str, pd.Series] = {}
        for sym in perp_symbols:
            f_parts = [load_funding_zip(downloaded_map[u]) for u in funding_urls[sym]]
            f_all = pd.concat(f_parts, ignore_index=True).drop_duplicates("timestamp_utc", keep="last")
            f_all = f_all[(f_all["timestamp_utc"] >= start_ts) & (f_all["timestamp_utc"] <= end_ts)]
            funding_series[f"{sym}_funding"] = f_all.set_index("timestamp_utc")["funding_rate"].sort_index()
        funding_df = pd.DataFrame(funding_series).sort_index()
        funding_df.index = pd.DatetimeIndex(funding_df.index, name="timestamp_utc")
        write_parquet(funding_df, out_dir / "funding.parquet")
        has_funding_written = True

    # Assemble sanitized liquidity.parquet (30s ±1% depth-band telemetry)
    has_liquidity_written = False
    total_glitches = 0
    glitches_by_symbol: dict[str, int] = {}
    if include_bookdepth:
        grid = build_uniform_close_grid(start, end, bar_freq)
        liq_cols: dict[str, pd.Series] = {}
        for sym in perp_symbols:
            d_parts = [load_bookdepth_zip(downloaded_map[u]) for u in depth_urls[sym]]
            d_all = pd.concat(d_parts, ignore_index=True).sort_values("timestamp_utc").drop_duplicates("timestamp_utc", keep="last")
            d_idx = d_all.set_index("timestamp_utc")
            bid_clean, g_bid = sanitize_depth_series_causal(d_idx["bid_1pct_usd"])
            ask_clean, g_ask = sanitize_depth_series_causal(d_idx["ask_1pct_usd"])
            tot_clean = bid_clean + ask_clean
            g_sym = int(g_bid + g_ask)
            glitches_by_symbol[sym] = g_sym
            total_glitches += g_sym

            sym_liq = pd.DataFrame(
                {
                    f"{sym}_depth_1pct_usd": tot_clean,
                    f"{sym}_bid_1pct_usd": bid_clean,
                    f"{sym}_ask_1pct_usd": ask_clean,
                },
                index=d_idx.index,
            )
            resampled_liq = sym_liq.resample(bar_freq, closed="right", label="right").last().reindex(grid).ffill(limit=max(2, ffill_limit))
            for col in resampled_liq.columns:
                liq_cols[col] = resampled_liq[col]

        liquidity_df = pd.DataFrame(liq_cols, index=grid)
        liquidity_df.index.name = "timestamp_utc"
        write_parquet(liquidity_df, out_dir / "liquidity.parquet")
        has_liquidity_written = True

    metadata: dict[str, Any] = {
        "dataset_id": dataset_id,
        "venue": "binance",
        "market_type": "usdm_perp",
        "bar_freq": bar_freq,
        "timestamp_alignment": "bar_close_utc",
        "price_source": "trade_klines",
        "start_utc": prices.index[0].isoformat(),
        "end_utc": prices.index[-1].isoformat(),
        "date_range_inclusive": [start.isoformat(), end.isoformat()],
        "assets": assets_list,
        "quotes": list(SUPPORTED_QUOTES),
        "has_funding": has_funding_written,
        "has_usdcusdt_spot": bool(include_usdcusdt_spot),
        "has_liquidity": has_liquidity_written,
        "liquidity_note": (
            "Sanitized 30s ±1% depth-band notional telemetry from Binance bookDepth (NOT tick L2 orderbook)."
            if has_liquidity_written
            else None
        ),
        "liquidity_glitches_filtered": total_glitches if has_liquidity_written else 0,
        "liquidity_glitches_by_symbol": glitches_by_symbol if has_liquidity_written else {},
        "row_count": int(prices.shape[0]),
        "column_count": int(prices.shape[1]),
        "missing_bar_ratios": missing_ratios,
        "generated_utc": utc_now_iso(),
        "source_urls": source_urls[:20] if len(source_urls) > 20 else source_urls,
        "source_url_count": len(source_urls),
    }
    write_json(metadata, out_dir / "metadata.json")
    print(f"[binance] {dataset_id}: wrote {out_dir} (rows={prices.shape[0]}, cols={prices.shape[1]}, glitches_filtered={total_glitches})")
    return out_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download Binance USD-M perp klines, funding, spot USDCUSDT, and optional bookDepth.")
    parser.add_argument("--dataset-id", required=True, help="Output dataset id under processed-root.")
    parser.add_argument("--start", required=True, help="Inclusive start date YYYY-MM-DD.")
    parser.add_argument("--end", required=True, help="Inclusive end date YYYY-MM-DD.")
    parser.add_argument("--bar-freq", default="5min", help="Target uniform bar frequency (e.g. 1min, 5min).")
    parser.add_argument("--assets", nargs="+", default=list(DEFAULT_ASSETS), help="Assets to fetch (USDC & USDT pairs).")
    parser.add_argument("--include-bookdepth", action="store_true", help="Also fetch sanitized ±1% bookDepth telemetry.")
    parser.add_argument("--cadence", choices=["auto", "monthly", "daily"], default="auto", help="Binance archive cadence.")
    parser.add_argument("--raw-root", default="data/raw/binance", help="Local raw archive cache root.")
    parser.add_argument("--processed-root", default="data/processed", help="Processed dataset output root.")
    parser.add_argument("--force", action="store_true", help="Force re-downloading cached archives.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_binance_usdm_dataset(
        dataset_id=args.dataset_id,
        start=parse_iso_date(args.start),
        end=parse_iso_date(args.end),
        bar_freq=args.bar_freq,
        assets=args.assets,
        include_bookdepth=bool(args.include_bookdepth),
        cadence=args.cadence,
        raw_root=Path(args.raw_root),
        processed_root=Path(args.processed_root),
        force=bool(args.force),
    )


if __name__ == "__main__":
    main()
