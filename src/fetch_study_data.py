"""One-command reproducible fetcher for all real market datasets in the study.

Datasets built under `data/processed/` (plus committed compact fixture under `data/fixtures/`):
1. `binance_usdm_2024_2025_5m` (2024-03-01 .. 2025-02-28, 12 months, 5-min bars resampled from
   Binance monthly 1m trade klines + real 8h fundingRate + Binance spot USDCUSDT 5m bars).
2. `bybit_svb_depeg_2023_1m` (2023-03-09 .. 2023-03-14, 6 days, 1-min Bybit Spot bars; also
   exports the compact 5-min fixture to `data/fixtures/bybit_svb_depeg_2023_5m.parquet`).
3. `binance_yen_unwind_2024_1m` (2024-08-03 .. 2024-08-09, 7 days, 1-min Binance USD-M perps
   + real 8h funding + spot USDCUSDT + causally sanitized ±1% bookDepth telemetry).
4. `binance_march_vol_2024_1m` (2024-03-11 .. 2024-03-16, 6 days, 1-min Binance USD-M perps
   + real 8h funding + spot USDCUSDT + causally sanitized ±1% bookDepth telemetry).
5. `binance_usdm_2024_2026_5m` (2024-03-01 .. 2026-11-29, dataset 1 continued for the holdout).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from src.binance_data import build_binance_usdm_dataset
from src.bybit_data import DEFAULT_BYBIT_SPOT_ASSETS, build_bybit_spot_dataset
from src.utils import DEFAULT_ASSETS

STUDY_DATASETS = (
    "bybit_svb_depeg_2023_1m",
    "binance_march_vol_2024_1m",
    "binance_yen_unwind_2024_1m",
    "binance_usdm_2024_2025_5m",
    "binance_usdm_2024_2026_5m",
)


def fetch_all_study_datasets(
    *,
    datasets: Sequence[str] = STUDY_DATASETS,
    raw_root: Path = Path("data/raw"),
    processed_root: Path = Path("data/processed"),
    fixture_dir: Path = Path("data/fixtures"),
    force: bool = False,
    max_workers: int = 8,
) -> dict[str, Path]:
    """Fetch and build requested real market datasets into `processed_root`."""
    selected = list(datasets)
    unknown = [d for d in selected if d not in STUDY_DATASETS]
    if unknown:
        raise ValueError(f"Unknown dataset ids: {unknown}. Valid: {list(STUDY_DATASETS)}")

    outputs: dict[str, Path] = {}

    if "bybit_svb_depeg_2023_1m" in selected:
        outputs["bybit_svb_depeg_2023_1m"] = build_bybit_spot_dataset(
            dataset_id="bybit_svb_depeg_2023_1m",
            start=date(2023, 3, 9),
            end=date(2023, 3, 14),
            bar_freq="1min",
            assets=DEFAULT_BYBIT_SPOT_ASSETS,
            raw_root=raw_root / "bybit",
            processed_root=processed_root,
            force=force,
            export_fixture_5m_path=fixture_dir / "bybit_svb_depeg_2023_5m.parquet",
            export_fixture_5m_meta_path=fixture_dir / "bybit_svb_depeg_2023_5m_metadata.json",
            fixture_start=date(2023, 3, 10),
            fixture_end=date(2023, 3, 12),
        )

    if "binance_march_vol_2024_1m" in selected:
        outputs["binance_march_vol_2024_1m"] = build_binance_usdm_dataset(
            dataset_id="binance_march_vol_2024_1m",
            start=date(2024, 3, 11),
            end=date(2024, 3, 16),
            bar_freq="1min",
            assets=DEFAULT_ASSETS,
            include_usdcusdt_spot=True,
            include_funding=True,
            include_bookdepth=True,
            cadence="daily",
            raw_root=raw_root / "binance",
            processed_root=processed_root,
            force=force,
            max_workers=max_workers,
        )

    if "binance_yen_unwind_2024_1m" in selected:
        outputs["binance_yen_unwind_2024_1m"] = build_binance_usdm_dataset(
            dataset_id="binance_yen_unwind_2024_1m",
            start=date(2024, 8, 3),
            end=date(2024, 8, 9),
            bar_freq="1min",
            assets=DEFAULT_ASSETS,
            include_usdcusdt_spot=True,
            include_funding=True,
            include_bookdepth=True,
            cadence="daily",
            raw_root=raw_root / "binance",
            processed_root=processed_root,
            force=force,
            max_workers=max_workers,
        )

    # Dataset 5 stops a day before month end, because the funding archive for the next month was not out
    for dataset_id, end in (
        ("binance_usdm_2024_2025_5m", date(2025, 2, 28)),
        ("binance_usdm_2024_2026_5m", date(2026, 11, 29)),
    ):
        if dataset_id not in selected:
            continue
        outputs[dataset_id] = build_binance_usdm_dataset(
            dataset_id=dataset_id,
            start=date(2024, 3, 1),
            end=end,
            bar_freq="5min",
            assets=DEFAULT_ASSETS,
            include_usdcusdt_spot=True,
            include_funding=True,
            include_bookdepth=False,
            cadence="monthly",
            raw_root=raw_root / "binance",
            processed_root=processed_root,
            force=force,
            max_workers=max_workers,
        )

    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch all real public market datasets for the study.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(STUDY_DATASETS),
        choices=list(STUDY_DATASETS),
        help="Subset of study datasets to build (default: all).",
    )
    parser.add_argument("--raw-root", default="data/raw", help="Raw archive cache root.")
    parser.add_argument("--processed-root", default="data/processed", help="Processed dataset root.")
    parser.add_argument("--fixture-dir", default="data/fixtures", help="Committed compact fixture folder.")
    parser.add_argument("--force", action="store_true", help="Force re-downloading cached raw files.")
    parser.add_argument("--max-workers", type=int, default=8, help="Concurrent Binance Vision download workers.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = fetch_all_study_datasets(
        datasets=args.datasets,
        raw_root=Path(args.raw_root),
        processed_root=Path(args.processed_root),
        fixture_dir=Path(args.fixture_dir),
        force=bool(args.force),
        max_workers=int(args.max_workers),
    )
    print("Study data fetch completed:")
    for name, path in outputs.items():
        print(f"- {name}: {path}")


if __name__ == "__main__":
    main()
