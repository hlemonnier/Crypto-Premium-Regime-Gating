"""Clean CLI and programmatic entry point for single-dataset runs and full study execution.

Usage:
  Single dataset / fixture run:
    python3 -m src.pipeline --dataset data/fixtures/bybit_svb_depeg_2023_5m.parquet --output-dir reports/runs/fixture

  Full multi-dataset research study (12m walk-forward + 1m stress episodes + ablations + sensitivity):
    python3 -m src.pipeline --study --config configs/config.yaml --output-dir reports/tables

  Fixed rules on four pairs after the development period (March 2025 to November 2026):
    python3 -m src.pipeline --holdout --config configs/config.yaml --output-dir reports/tables
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.backtest import BacktestConfig
from src.decomposition import DecompositionConfig, infer_bar_minutes
from src.evaluation import (
    bootstrap_daily_net_return,
    daily_returns,
    run_ablation_and_benchmarks,
    run_cross_pair_comparison,
    run_fee_latency_sensitivity,
    run_purged_walkforward,
    validate_grid,
)
from src.regimes import RegimeConfig
from src.strategy import CalibratedEdgeConfig, StrategyConfig


def _build_dataclass(cls: Any, data: dict[str, Any] | None) -> Any:
    raw = data or {}
    unknown = sorted(set(raw) - {f.name for f in fields(cls)})
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} settings: {unknown}")
    return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})


def load_config(path: str | Path) -> dict[str, Any]:
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError("Top-level config must be a YAML mapping.")

    # Validate the whole file even when a short demo does not run every stage.
    sections = {
        "data": {"default_dataset", "target_asset", "proxy_assets", "quote_a", "quote_b"},
        "walkforward": {"min_train_months", "embargo_hours", "min_train_trades", "grid"},
        "sensitivity": {"fee_bps_per_leg_grid", "latency_bars_grid"},
        "holdout": {"assets", "development_end", "fee_bps_per_leg_grid", "latency_bars_grid", "bootstrap_block_days"},
        "outputs": {"tables_dir"},
    }
    for name, cls in (
        ("decomposition", DecompositionConfig),
        ("regimes", RegimeConfig),
        ("strategy", StrategyConfig),
        ("backtest", BacktestConfig),
        ("calibrated_edge", CalibratedEdgeConfig),
    ):
        sections[name] = {field.name for field in fields(cls)}
    for name, settings in data.items():
        if name not in sections:
            raise ValueError(f"Unknown config section: {name}")
        if not isinstance(settings, dict):
            raise ValueError(f"{name} must be a YAML mapping.")
        for key in settings:
            if key not in sections[name]:
                raise ValueError(f"Unknown setting: {name}.{key}")
    if "grid" in data.get("walkforward", {}):
        validate_grid(data["walkforward"]["grid"])
    return data


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)
    if not isinstance(df.index, pd.DatetimeIndex):
        if "timestamp_utc" in df.columns:
            df = df.set_index("timestamp_utc")
        df.index = pd.to_datetime(df.index, utc=True)
    else:
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        else:
            df.index = df.index.tz_convert("UTC")
    df = df.loc[~df.index.duplicated(keep="last")].sort_index()
    df.index.name = "timestamp_utc"
    return df


def load_dataset(path: str | Path) -> dict[str, Any]:
    """Load a dataset directory (prices/funding/liquidity/metadata) or standalone parquet fixture."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Dataset path not found: {target}")

    funding: pd.DataFrame | None = None
    liquidity: pd.DataFrame | None = None
    metadata: dict[str, Any] = {}

    if target.is_dir():
        price_path = target / "prices.parquet"
        if not price_path.exists():
            price_path = target / "prices.csv"
        if not price_path.exists():
            raise FileNotFoundError(f"No prices.parquet or prices.csv in {target}")
        prices = _read_table(price_path)

        for stem, key in (("funding", "funding"), ("liquidity", "liquidity")):
            p_pq = target / f"{stem}.parquet"
            p_csv = target / f"{stem}.csv"
            chosen = p_pq if p_pq.exists() else (p_csv if p_csv.exists() else None)
            if chosen is not None:
                tbl = _read_table(chosen)
                if key == "funding":
                    funding = tbl
                else:
                    liquidity = tbl

        meta_path = target / "metadata.json"
        if meta_path.exists():
            with meta_path.open("r", encoding="utf-8") as handle:
                metadata = json.load(handle)
        dataset_id = str(metadata.get("dataset_id") or target.name)
    else:
        prices = _read_table(target)
        meta_candidate = target.with_name(f"{target.stem}_metadata.json")
        if meta_candidate.exists():
            with meta_candidate.open("r", encoding="utf-8") as handle:
                metadata = json.load(handle)
        dataset_id = str(metadata.get("dataset_id") or target.stem)

    bar_freq = metadata.get("bar_freq")
    if not bar_freq:
        mins = infer_bar_minutes(prices.index)
        bar_freq = f"{max(1, round(mins))}min"

    return {
        "dataset_id": dataset_id,
        "prices": prices,
        "funding": funding,
        "liquidity": liquidity,
        "metadata": metadata,
        "bar_freq": str(bar_freq),
    }


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert non-finite floats to None and NumPy scalars to native Python types for RFC-8259 JSON."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _write_compact_parquet(df: pd.DataFrame, path: Path) -> None:
    """Write plotting/time-series parquet compactly (float32 + zstd) to keep repo tables lean."""
    compact = df.copy()
    for col in compact.columns:
        dtype = compact[col].dtype
        if pd.api.types.is_float_dtype(dtype):
            compact[col] = compact[col].astype("float32")
        elif pd.api.types.is_integer_dtype(dtype):
            cmin, cmax = compact[col].min(), compact[col].max()
            if pd.notna(cmin) and pd.notna(cmax) and cmin >= -128 and cmax <= 127:
                compact[col] = compact[col].astype("int8")
            else:
                compact[col] = compact[col].astype("int32")
        elif pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype):
            compact[col] = compact[col].astype("category")
    compact.to_parquet(path, index=True, compression="zstd")


def _extract_configs(config: dict[str, Any]) -> tuple[DecompositionConfig, RegimeConfig, StrategyConfig, BacktestConfig]:
    data_sec = config.get("data", {})
    decomp_sec = dict(config.get("decomposition", {}))
    for shared_key in ("target_asset", "proxy_assets", "quote_a", "quote_b"):
        if shared_key in data_sec and shared_key not in decomp_sec:
            decomp_sec[shared_key] = data_sec[shared_key]
    bt_sec = dict(config.get("backtest", {}))
    for shared_key in ("target_asset", "quote_a", "quote_b"):
        if shared_key in data_sec and shared_key not in bt_sec:
            bt_sec[shared_key] = data_sec[shared_key]

    return (
        _build_dataclass(DecompositionConfig, decomp_sec),
        _build_dataclass(RegimeConfig, config.get("regimes")),
        _build_dataclass(StrategyConfig, config.get("strategy")),
        _build_dataclass(BacktestConfig, bt_sec),
    )


def run_single_dataset(
    dataset_path: str | Path,
    config: dict[str, Any],
    *,
    output_dir: str | Path | None = None,
    n_boot: int = 500,
) -> dict[str, Any]:
    """Run full decomposition, regime detection, ablations, and benchmarks on one dataset."""
    ds = load_dataset(dataset_path)
    decomp_cfg, regime_cfg, strategy_cfg, backtest_cfg = _extract_configs(config)

    res = run_ablation_and_benchmarks(
        ds["prices"],
        funding=ds["funding"],
        liquidity=ds["liquidity"],
        decomp_cfg=decomp_cfg,
        regime_cfg=regime_cfg,
        strategy_cfg=strategy_cfg,
        backtest_cfg=backtest_cfg,
        bar_freq=ds["bar_freq"],
        n_boot=n_boot,
    )
    res["dataset_id"] = ds["dataset_id"]
    res["bar_freq"] = ds["bar_freq"]
    res["metadata"] = ds["metadata"]

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        res["metrics"].to_csv(out / "metrics.csv", index=False)
        res["attribution"].to_csv(out / "regime_attribution.csv", index=False)
        res["bootstrap"].to_csv(out / "bootstrap_deltas.csv", index=False)
        res["logs"]["05_upgraded_v2"].to_csv(out / "trade_log_upgraded_v2.csv", index=True)
        res["logs"]["01_naive_2leg"].to_csv(out / "trade_log_naive_2leg.csv", index=True)
        res["logs"]["00_legacy_v1_honest"].to_csv(out / "trade_log_legacy_v1_honest.csv", index=True)
        signal_out = pd.concat([res["decomp"], res["regimes"], res["signals_v2"]], axis=1)
        _write_compact_parquet(signal_out, out / "signal_frame.parquet")
        with (out / "self_excitation_diagnostics.json").open("w", encoding="utf-8") as handle:
            json.dump(_sanitize_json(res["self_excitation_diagnostics"]), handle, indent=2, allow_nan=False)

    return res


def run_full_study(
    config: dict[str, Any],
    *,
    data_root: str | Path = "data/processed",
    output_dir: str | Path = "reports/tables",
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Run the complete multi-dataset empirical research study and export clean tables."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(data_root)
    decomp_cfg, regime_cfg, strategy_cfg, backtest_cfg = _extract_configs(config)

    # Discover study datasets in deterministic order
    study_order = [
        "binance_usdm_2024_2025_5m",
        "bybit_svb_depeg_2023_1m",
        "binance_march_vol_2024_1m",
        "binance_yen_unwind_2024_1m",
    ]
    dataset_paths: list[Path] = []
    for name in study_order:
        p = root / name
        if p.exists():
            dataset_paths.append(p)
    if not dataset_paths:
        raise FileNotFoundError(
            f"No study datasets found in {root}. Run python -m src.fetch_study_data first, "
            "or omit --study to try the bundled fixture."
        )

    all_metrics: list[pd.DataFrame] = []
    all_attr: list[pd.DataFrame] = []
    all_boot: list[pd.DataFrame] = []
    se_summary: dict[str, Any] = {}
    wf_res: dict[str, Any] = {}
    sens_df = pd.DataFrame()

    for ds_path in dataset_paths:
        ds = load_dataset(ds_path)
        ds_id = ds["dataset_id"]
        print(f"[study] Evaluating dataset: {ds_id} ({len(ds['prices'])} rows, freq={ds['bar_freq']})")

        res = run_ablation_and_benchmarks(
            ds["prices"],
            funding=ds["funding"],
            liquidity=ds["liquidity"],
            decomp_cfg=decomp_cfg,
            regime_cfg=regime_cfg,
            strategy_cfg=strategy_cfg,
            backtest_cfg=backtest_cfg,
            bar_freq=ds["bar_freq"],
            n_boot=n_boot,
        )
        met = res["metrics"].copy()
        met.insert(0, "dataset_id", ds_id)
        all_metrics.append(met)

        for table, frames in ((res["attribution"], all_attr), (res["bootstrap"], all_boot)):
            table.insert(0, "dataset_id", ds_id)
            frames.append(table)

        se_summary[ds_id] = res["self_excitation_diagnostics"]

        # Export compact per-dataset signal/equity artifacts for plotting
        ds_out = out / ds_id
        ds_out.mkdir(parents=True, exist_ok=True)
        res["metrics"].to_csv(ds_out / "ablation_metrics.csv", index=False)
        plot_frame = pd.DataFrame(
            {
                "p_raw_bps": res["decomp"]["p_raw"] * 1e4,
                "fx_xsec_bps": res["decomp"]["fx_xsec"] * 1e4,
                "fx_hat_bps": res["decomp"]["fx_hat"] * 1e4,
                "basis_raw_bps": res["decomp"]["basis_raw"] * 1e4,
                "basis_dislocation_bps": res["decomp"]["basis_dislocation"] * 1e4,
                "z_innov": res["decomp"]["z_innov"],
                "vol_ratio": res["regimes"]["vol_ratio"],
                "stress_prob": res["regimes"]["stress_prob"],
                "cusum_var": res["regimes"]["cusum_var"],
                "depeg_flag": res["regimes"]["depeg_flag"].astype(int),
                "regime": res["regimes"]["regime"],
                "ingarch_n": res["regimes"]["ingarch_n"],
                "hawkes_n": res["regimes"]["hawkes_n"],
                "v2_pos": res["logs"]["05_upgraded_v2"]["pos_exec"],
                "v2_equity": res["logs"]["05_upgraded_v2"]["equity"],
                "v2_drawdown": res["logs"]["05_upgraded_v2"]["drawdown"],
                "naive_equity": res["logs"]["01_naive_2leg"]["equity"],
                "naive_drawdown": res["logs"]["01_naive_2leg"]["drawdown"],
                "legacy_equity": res["logs"]["00_legacy_v1_honest"]["equity"],
                "legacy_drawdown": res["logs"]["00_legacy_v1_honest"]["drawdown"],
            },
            index=ds["prices"].index,
        )
        if len(plot_frame) > 20_000:
            agg_map = dict.fromkeys(plot_frame.columns, "last")
            for max_col in ("depeg_flag", "vol_ratio", "stress_prob", "cusum_var", "ingarch_n", "hawkes_n"):
                if max_col in agg_map:
                    agg_map[max_col] = "max"
            for min_col in ("v2_drawdown", "naive_drawdown", "legacy_drawdown"):
                if min_col in agg_map:
                    agg_map[min_col] = "min"
            plot_frame = plot_frame.resample("1h").agg(agg_map).dropna(how="all")
        _write_compact_parquet(plot_frame, ds_out / "timeseries.parquet")

        # Run purged walk-forward + full fee/latency capacity surface on the continuous 12m dataset
        if ds_id == "binance_usdm_2024_2025_5m":
            print(f"[study] Running purged & embargoed monthly walk-forward on {ds_id}...")
            wf_cfg = config.get("walkforward", {})
            wf_res = run_purged_walkforward(
                ds["prices"],
                funding=ds["funding"],
                liquidity=ds["liquidity"],
                decomp_cfg=decomp_cfg,
                regime_cfg=regime_cfg,
                strategy_cfg=strategy_cfg,
                backtest_cfg=backtest_cfg,
                grid_spec=wf_cfg.get("grid"),
                min_train_months=int(wf_cfg.get("min_train_months", 3)),
                embargo_hours=float(wf_cfg.get("embargo_hours", 24.0)),
                min_train_trades=int(wf_cfg.get("min_train_trades", 15)),
                bar_freq=ds["bar_freq"],
                n_boot=n_boot,
            )
            wf_res["fold_metrics"].to_csv(out / "walkforward_folds.csv", index=False)
            wf_res["stitched_summary"].to_csv(out / "walkforward_oos_summary.csv", index=False)
            wf_res["bootstrap"].to_csv(out / "walkforward_oos_bootstrap.csv", index=False)
            _write_compact_parquet(wf_res["stitched_returns"], out / "walkforward_oos_returns.parquet")

            print(f"[study] Running fee & latency capacity surface on {ds_id}...")
            sens_cfg = config.get("sensitivity", {})
            sens_df = run_fee_latency_sensitivity(
                ds["prices"],
                funding=ds["funding"],
                liquidity=ds["liquidity"],
                decomp_cfg=decomp_cfg,
                regime_cfg=regime_cfg,
                strategy_cfg=strategy_cfg,
                backtest_cfg=backtest_cfg,
                fee_grid_bps=sens_cfg.get("fee_bps_per_leg_grid"),
                latency_grid_bars=sens_cfg.get("latency_bars_grid"),
                bar_freq=ds["bar_freq"],
            )
            sens_df.to_csv(out / "fee_latency_sensitivity.csv", index=False)

    metrics_all = pd.concat(all_metrics, ignore_index=True)
    attr_all = pd.concat(all_attr, ignore_index=True)
    boot_all = pd.concat(all_boot, ignore_index=True)

    metrics_all.to_csv(out / "study_ablation_metrics.csv", index=False)
    attr_all.to_csv(out / "study_regime_attribution.csv", index=False)
    boot_all.to_csv(out / "study_bootstrap_deltas.csv", index=False)

    summary_payload = {
        "datasets_evaluated": [p.name for p in dataset_paths],
        "self_excitation_diagnostics": se_summary,
        "has_walkforward": bool(wf_res and not wf_res.get("stitched_summary", pd.DataFrame()).empty),
        "has_sensitivity": not sens_df.empty,
    }
    with (out / "study_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(_sanitize_json(summary_payload), handle, indent=2, allow_nan=False)

    print(f"[study] Complete. Exported clean tables to {out}")
    return {
        "metrics_all": metrics_all,
        "attribution_all": attr_all,
        "bootstrap_all": boot_all,
        "walkforward": wf_res,
        "sensitivity": sens_df,
        "summary": summary_payload,
    }


def run_holdout_study(
    config: dict[str, Any],
    *,
    dataset_path: str | Path = "data/processed/binance_usdm_2024_2026_5m",
    output_dir: str | Path = "reports/tables",
    n_boot: int = 1000,
) -> dict[str, pd.DataFrame]:
    """Run the configured rules after the period they were developed on, and continue the walk-forward."""
    out = Path(output_dir) / "holdout"
    out.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(dataset_path)
    prices, funding = ds["prices"], ds["funding"]
    decomp_cfg, regime_cfg, strategy_cfg, backtest_cfg = _extract_configs(config)
    section = config["holdout"]
    base = (backtest_cfg.fee_bps_per_leg, backtest_cfg.execution_delay_bars)
    scenarios = [base]
    scenarios += [(fee, base[1]) for fee in section["fee_bps_per_leg_grid"] if fee != base[0]]
    scenarios += [(base[0], delay) for delay in section["latency_bars_grid"] if delay != base[1]]
    split = pd.Timestamp(section["development_end"], tz="UTC")

    print(f"[holdout] Running fixed rules on {section['assets']} ({len(prices)} rows)")
    res = run_cross_pair_comparison(
        prices,
        windows={"development": (prices.index[0], split), "holdout": (split, prices.index[-1])},
        assets=section["assets"],
        funding=funding,
        decomp_cfg=decomp_cfg,
        regime_cfg=regime_cfg,
        strategy_cfg=strategy_cfg,
        edge_cfg=_build_dataclass(CalibratedEdgeConfig, config.get("calibrated_edge")),
        backtest_cfg=backtest_cfg,
        scenarios=scenarios,
        bar_freq=ds["bar_freq"],
    )

    returns = res["returns"].filter(like="holdout/").dropna()
    target = str(section["assets"][0])
    boot_rows: list[dict[str, Any]] = []
    for pair in (target, "book"):
        edge = returns[f"holdout/calibrated_edge/{pair}"]
        for name in ("cash", "naive_2leg", "upgraded_v2"):
            benchmark = None if name == "cash" else returns[f"holdout/{name}/{pair}"]
            for block_days in section["bootstrap_block_days"]:
                interval = bootstrap_daily_net_return(edge, benchmark, block_days=block_days, n_boot=n_boot)
                boot_rows.append({"rule": "calibrated_edge", "pair": pair, "benchmark": name, "block_days": block_days, **interval})
    daily = pd.DataFrame({name.removeprefix("holdout/"): daily_returns(returns[name]) for name in returns}) * 1e4
    daily.index.name = "date_utc"

    print("[holdout] Continuing the monthly walk-forward...")
    wf_cfg = config.get("walkforward", {})
    wf = run_purged_walkforward(
        prices,
        funding=funding,
        decomp_cfg=decomp_cfg,
        regime_cfg=regime_cfg,
        strategy_cfg=strategy_cfg,
        backtest_cfg=backtest_cfg,
        grid_spec=wf_cfg.get("grid"),
        min_train_months=int(wf_cfg.get("min_train_months", 3)),
        embargo_hours=float(wf_cfg.get("embargo_hours", 24.0)),
        min_train_trades=int(wf_cfg.get("min_train_trades", 15)),
        bar_freq=ds["bar_freq"],
        n_boot=n_boot,
    )

    tables = {
        "fixed_rules": res["summary"],
        "bootstrap": pd.DataFrame(boot_rows),
        "daily_returns_bps": daily.round(4).reset_index(),
        "walkforward_folds": wf["fold_metrics"],
        "walkforward_oos_summary": wf["stitched_summary"],
    }
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    print(f"[holdout] Complete. Exported clean tables to {out}")
    return tables


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Crypto Premium Regime Gating — Causal Quant Pipeline")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to YAML config.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dataset", default=None, help="Path to single dataset directory or parquet fixture.")
    mode.add_argument("--study", action="store_true", help="Run full multi-dataset study + walk-forward + sensitivity.")
    mode.add_argument("--holdout", action="store_true", help="Run the fixed rules on four pairs after the development period.")
    parser.add_argument("--data-root", default="data/processed", help="Processed datasets directory for --study and --holdout.")
    parser.add_argument("--output-dir", default=None, help="Output directory for exported tables.")
    parser.add_argument("--n-boot", type=int, default=500, help="Bootstrap replications.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    out_dir = args.output_dir or config.get("outputs", {}).get("tables_dir", "reports/tables")
    if args.study:
        run_full_study(config, data_root=args.data_root, output_dir=out_dir, n_boot=args.n_boot)
        return

    if args.holdout:
        dataset_path = Path(args.data_root) / "binance_usdm_2024_2026_5m"
        run_holdout_study(config, dataset_path=dataset_path, output_dir=out_dir, n_boot=args.n_boot)
        return

    dataset = args.dataset or config.get("data", {}).get("default_dataset", "data/fixtures/bybit_svb_depeg_2023_5m.parquet")
    res = run_single_dataset(dataset, config, output_dir=out_dir, n_boot=args.n_boot)
    cols = ["variant", "track", "cum_return_bps", "sharpe_ann", "t_stat_lo", "max_drawdown_bps", "n_trades", "turnover"]
    disp = res["metrics"][[c for c in cols if c in res["metrics"].columns]]
    print(f"Completed dataset={res['dataset_id']} (freq={res['bar_freq']}):")
    print(disp.to_string(index=False))


if __name__ == "__main__":
    main()
