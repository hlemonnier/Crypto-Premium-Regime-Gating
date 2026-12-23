"""Causal OHLCV market-data ingestion, resampling, and bar-close panel construction."""

from __future__ import annotations

import argparse
import glob
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.utils import (
    OHLCV_FIELDS,
    align_open_to_close_timestamp,
    parse_timestamp_utc,
    write_parquet,
)

TIMESTAMP_CANDIDATES = ("timestamp_utc", "close_time", "open_time", "timestamp", "time", "datetime", "ts")
SYMBOL_CANDIDATES = ("symbol", "instId", "instrument", "ticker")


@dataclass(frozen=True)
class IngestConfig:
    """Configuration for causal OHLCV resampling and sanity filtering."""

    bar_freq: str = "1min"
    ffill_limit: int = 2
    min_positive_price: float = 1e-12
    # Strictly causal sanity check: drop only impossible zero/negative prices or
    # extreme >50% single-bar corrupt prints (never removes real 1-15% depeg moves).
    max_single_bar_abs_log_return: float = 0.50


def _pick_column(candidates: Sequence[str], columns: Sequence[str]) -> str | None:
    colset = set(columns)
    for cand in candidates:
        if cand in colset:
            return cand
    return None


def expand_input_globs(patterns: Sequence[str]) -> list[Path]:
    """Expand file paths and recursive globs (supporting `**`)."""
    out: list[Path] = []
    for pattern in patterns:
        matches = sorted(glob.glob(str(pattern), recursive=True))
        if matches:
            out.extend(Path(m) for m in matches)
        else:
            out.append(Path(pattern))
    return out


def read_ohlcv_file(
    path: str | Path,
    *,
    symbol_override: str | None = None,
    timestamps_are_open: bool = False,
    native_bar_freq: str = "1min",
    column_map: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Read a raw CSV/Parquet/ZIP OHLCV file into normalized bar-close UTC schema."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Input file not found: {file_path}")

    suffixes = [s.lower() for s in file_path.suffixes]
    if ".parquet" in suffixes:
        df = pd.read_parquet(file_path)
    elif ".csv" in suffixes or ".gz" in suffixes:
        df = pd.read_csv(file_path)
    elif ".zip" in suffixes:
        with ZipFile(file_path) as archive:
            names = [n for n in archive.namelist() if not n.endswith("/")]
            if not names:
                raise ValueError(f"Zip archive is empty: {file_path}")
            with archive.open(names[0]) as handle:
                df = pd.read_csv(handle)
    else:
        raise ValueError(f"Unsupported file format: {file_path.name}")

    if column_map:
        df = df.rename(columns=dict(column_map))

    # An `open_time` column holds bar opens with or without the flag. `close_time` never needs a shift.
    candidates = ("open_time", *TIMESTAMP_CANDIDATES) if timestamps_are_open else TIMESTAMP_CANDIDATES
    ts_col = _pick_column(candidates, df.columns)
    close_col = _pick_column(("close", "price", "last_price"), df.columns)
    if ts_col is None or close_col is None:
        raise ValueError(f"Could not infer timestamp/close columns in {file_path.name}: {list(df.columns)}")

    ts = parse_timestamp_utc(df[ts_col])
    if timestamps_are_open or ts_col == "open_time":
        ts = pd.Series(align_open_to_close_timestamp(ts, native_bar_freq), index=df.index)

    close = pd.to_numeric(df[close_col], errors="coerce")
    out = pd.DataFrame({"timestamp_utc": ts, "close": close})
    for field in ("open", "high", "low"):
        if field in df.columns:
            out[field] = pd.to_numeric(df[field], errors="coerce")
        else:
            out[field] = close
    out["volume"] = pd.to_numeric(df["volume"], errors="coerce") if "volume" in df.columns else 0.0
    qvol_col = _pick_column(("quote_volume", "quote_asset_volume", "turnover"), df.columns)
    if qvol_col is not None:
        out["quote_volume"] = pd.to_numeric(df[qvol_col], errors="coerce")
    else:
        out["quote_volume"] = out["close"] * out["volume"]

    if symbol_override is not None:
        out["symbol"] = str(symbol_override)
    else:
        sym_col = _pick_column(SYMBOL_CANDIDATES, df.columns)
        if sym_col is None:
            raise ValueError(f"Missing symbol column in {file_path.name} and no symbol_override provided.")
        out["symbol"] = df[sym_col].astype(str)

    return out


def sanitize_ohlcv_causal(frame: pd.DataFrame, cfg: IngestConfig) -> pd.DataFrame:
    """Apply strictly causal, bounded price sanity checks to a single-symbol OHLCV frame.

    Unlike full-sample MAD glitch filters (which leak future dispersion and delete genuine
    depeg crash bars), this filter only drops:
    1. NaN / non-positive prices or negative volumes.
    2. Single-bar corrupt prints exceeding `max_single_bar_abs_log_return` (default 0.50 = >65% jump)
       compared strictly to the prior valid close. When the next print confirms the new level, that
       print becomes the reference, so one bad close cannot reject the rest of the series.
    """
    if frame.empty:
        return frame.copy()

    df = frame.copy()
    df["timestamp_utc"] = parse_timestamp_utc(df["timestamp_utc"])
    for col in OHLCV_FIELDS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["timestamp_utc", "close"])
    df = df[df["close"] > cfg.min_positive_price].copy()
    df = df.sort_values("timestamp_utc").drop_duplicates(subset=["timestamp_utc"], keep="last")

    # Enforce OHLC internal consistency without lookahead
    df["open"] = df["open"].where(df["open"] > cfg.min_positive_price, df["close"])
    df["high"] = np.maximum(df["high"].where(df["high"] > cfg.min_positive_price, df["close"]), np.maximum(df["open"], df["close"]))
    df["low"] = np.minimum(df["low"].where(df["low"] > cfg.min_positive_price, df["close"]), np.minimum(df["open"], df["close"]))
    df["volume"] = df["volume"].fillna(0.0).clip(lower=0.0)
    df["quote_volume"] = df["quote_volume"].fillna(df["close"] * df["volume"]).clip(lower=0.0)

    # Causal corrupt-print check against immediately preceding bar close
    if cfg.max_single_bar_abs_log_return > 0 and len(df) > 1:
        closes = df["close"].to_numpy(dtype=float)
        keep = np.ones(len(closes), dtype=bool)
        last_valid = closes[0]
        limit = float(cfg.max_single_bar_abs_log_return)
        for i in range(1, len(closes)):
            near_valid = abs(np.log(closes[i] / last_valid)) <= limit
            confirms_rejected = not keep[i - 1] and abs(np.log(closes[i] / closes[i - 1])) <= limit
            if near_valid or confirms_rejected:
                last_valid = closes[i]
            else:
                keep[i] = False
        df = df.loc[keep].copy()

    return df.reset_index(drop=True)


def resample_ohlcv_bar_close(
    frame: pd.DataFrame,
    *,
    bar_freq: str,
    grid: pd.DatetimeIndex,
    ffill_limit: int = 2,
) -> tuple[pd.DataFrame, float]:
    """Resample a bar-close-aligned single-symbol OHLCV frame onto a uniform UTC close grid.

    Uses `closed='right', label='right'` so that 1m bar closes in `(t - freq, t]` aggregate
    strictly causally into the bar stamped at close time `t`.

    Returns `(resampled_df, raw_missing_ratio)`.
    """
    if frame.empty:
        empty = pd.DataFrame(index=grid, columns=list(OHLCV_FIELDS), dtype=float)
        empty.index.name = "timestamp_utc"
        return empty, 1.0

    indexed = frame.set_index("timestamp_utc").sort_index()
    agg = indexed.resample(bar_freq, closed="right", label="right").agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
            "quote_volume": "sum",
        }
    )
    reindexed = agg.reindex(grid)
    raw_missing_ratio = float(reindexed["close"].isna().mean())

    # Causal bounded forward-fill on close; fill OHLC of ffilled gaps with prior close and volume=0
    missing_mask = reindexed["close"].isna()
    filled_close = reindexed["close"].ffill(limit=int(ffill_limit)) if int(ffill_limit) > 0 else reindexed["close"]
    reindexed["close"] = filled_close
    for col in ("open", "high", "low"):
        reindexed[col] = reindexed[col].where(~missing_mask, filled_close)
    reindexed["volume"] = reindexed["volume"].where(~missing_mask, 0.0).fillna(0.0)
    reindexed["quote_volume"] = reindexed["quote_volume"].where(~missing_mask, 0.0).fillna(0.0)
    reindexed.index.name = "timestamp_utc"
    return reindexed, raw_missing_ratio


def build_uniform_close_grid(start: date, end: date, bar_freq: str) -> pd.DatetimeIndex:
    """Build exact uniform UTC bar-close grid covering inclusive dates [start, end].

    For `start=2024-03-01`, `end=2024-03-01`, `bar_freq='5min'`:
    first bar closes at `2024-03-01 00:05:00+00:00`, last closes at `2024-03-02 00:00:00+00:00`
    (exact 288 bars/day).
    """
    delta = pd.to_timedelta(bar_freq)
    if delta <= pd.Timedelta(0):
        raise ValueError(f"bar_freq must be positive, got {bar_freq!r}")
    start_open = pd.Timestamp(datetime.combine(start, datetime.min.time(), tzinfo=timezone.utc))
    end_close = pd.Timestamp(datetime.combine(end + timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc))
    first_close = start_open + delta
    return pd.date_range(start=first_close, end=end_close, freq=bar_freq, tz="UTC", name="timestamp_utc")


def build_wide_prices_panel(
    symbol_frames: Mapping[str, pd.DataFrame],
    *,
    start: date,
    end: date,
    cfg: IngestConfig,
    symbol_order: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Build a uniform bar-close wide OHLCV DataFrame matching the shared data contract."""
    grid = build_uniform_close_grid(start, end, cfg.bar_freq)
    ordered_symbols = list(symbol_order) if symbol_order is not None else sorted(symbol_frames.keys())

    parts: list[pd.DataFrame] = []
    missing_ratios: dict[str, float] = {}
    for symbol in ordered_symbols:
        raw_sym = symbol_frames.get(symbol)
        if raw_sym is None or raw_sym.empty:
            continue
        clean = sanitize_ohlcv_causal(raw_sym, cfg)
        resampled, miss_ratio = resample_ohlcv_bar_close(
            clean,
            bar_freq=cfg.bar_freq,
            grid=grid,
            ffill_limit=cfg.ffill_limit,
        )
        missing_ratios[symbol] = round(miss_ratio, 6)
        renamed = resampled.rename(columns={field: f"{symbol}_{field}" for field in OHLCV_FIELDS})
        parts.append(renamed)

    if not parts:
        raise ValueError("No non-empty symbol tables available to build wide prices panel.")

    panel = pd.concat(parts, axis=1)
    panel.index = pd.DatetimeIndex(panel.index, name="timestamp_utc")
    return panel, missing_ratios


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build uniform bar-close wide OHLCV parquet from raw files.")
    parser.add_argument("--inputs", nargs="+", required=True, help="Input files or recursive globs.")
    parser.add_argument("--start", required=True, help="Inclusive start date YYYY-MM-DD.")
    parser.add_argument("--end", required=True, help="Inclusive end date YYYY-MM-DD.")
    parser.add_argument("--bar-freq", default="1min", help="Target bar frequency (e.g. 1min, 5min).")
    parser.add_argument("--ffill-limit", type=int, default=2, help="Max causal forward-fill bars.")
    parser.add_argument("--timestamps-are-open", action="store_true", help="Shift input open timestamps to bar close.")
    parser.add_argument("--native-bar-freq", default="1min", help="Native input bar frequency when shifting open->close.")
    parser.add_argument("--output-path", default="data/processed/custom/prices.parquet", help="Output parquet path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    files = expand_input_globs(args.inputs)
    tables = [
        read_ohlcv_file(
            p,
            timestamps_are_open=bool(args.timestamps_are_open),
            native_bar_freq=str(args.native_bar_freq),
        )
        for p in files
    ]
    combined = pd.concat(tables, ignore_index=True)
    by_symbol = {str(sym): grp.drop(columns=["symbol"]) for sym, grp in combined.groupby("symbol", sort=True)}
    cfg = IngestConfig(bar_freq=args.bar_freq, ffill_limit=args.ffill_limit)
    panel, missing = build_wide_prices_panel(
        by_symbol,
        start=datetime.strptime(args.start, "%Y-%m-%d").date(),
        end=datetime.strptime(args.end, "%Y-%m-%d").date(),
        cfg=cfg,
    )
    out_path = write_parquet(panel, args.output_path)
    print(f"Saved {out_path} shape={panel.shape} missing={missing}")


if __name__ == "__main__":
    main()
