"""Publication-grade figure generation for the Crypto Premium Regime Gating study."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import gridspec

PALETTE = {
    "navy": "#0F4C81",
    "navy_light": "#3B82B6",
    "slate": "#64748B",
    "slate_light": "#CBD5E1",
    "crimson": "#C0392B",
    "crimson_soft": "#FDECEC",
    "teal": "#0E7C7B",
    "amber": "#D97706",
    "amber_soft": "#FEF3C7",
    "plum": "#6D28D9",
    "ink": "#1E293B",
    "muted": "#475569",
    "grid": "#E2E8F0",
    "zero": "#64748B",
}


@dataclass(frozen=True)
class PlotStyle:
    dpi: int = 150
    font_family: str = "DejaVu Sans"


def _apply_style(style: PlotStyle) -> None:
    plt.rcParams.update(
        {
            "font.family": style.font_family,
            "font.size": 9.5,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "axes.labelcolor": PALETTE["ink"],
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["muted"],
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E2E8F0",
            "legend.framealpha": 0.92,
            "grid.color": PALETTE["grid"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.65,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.16,
        }
    )


def _despine(ax: plt.Axes, *, keep_right: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    if not keep_right:
        ax.spines["right"].set_visible(False)


def _shade_regime_spans(
    ax: plt.Axes,
    index: pd.DatetimeIndex,
    mask: np.ndarray,
    *,
    color: str,
    alpha: float,
    label: str | None = None,
) -> None:
    """Shade contiguous True intervals of a boolean mask cleanly with axvspan."""
    arr = np.asarray(mask, dtype=bool)
    if arr.size == 0 or not arr.any():
        return
    padded = np.concatenate([[False], arr, [False]])
    diff = np.diff(padded.astype(int))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0] - 1
    first = True
    for s, e in zip(starts, ends, strict=True):
        ax.axvspan(
            index[s],
            index[e],
            color=color,
            alpha=alpha,
            linewidth=0.0,
            label=label if first else None,
            zorder=0,
        )
        first = False


def _format_time_axis(ax: plt.Axes, *, fmt: str = "%b %d", daily: bool = True) -> None:
    if daily:
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    else:
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5, maxticks=9))
    ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt))


def plot_fig1_svb_depeg_decomposition(
    tables_dir: Path,
    output_path: Path,
    style: PlotStyle = PlotStyle(),
) -> Path:
    """Figure 1: SVB USDC depeg decomposition, causal circuit-breaker gating, and drawdown protection."""
    _apply_style(style)
    ts_path = tables_dir / "bybit_svb_depeg_2023_1m" / "timeseries.parquet"
    ab_path = tables_dir / "bybit_svb_depeg_2023_1m" / "ablation_metrics.csv"
    boot_path = tables_dir / "study_bootstrap_deltas.csv"
    if not ts_path.exists():
        raise FileNotFoundError(f"Missing timeseries parquet: {ts_path}")

    ts = pd.read_parquet(ts_path).sort_index()
    ab = pd.read_csv(ab_path).set_index("variant") if ab_path.exists() else pd.DataFrame()

    v2_dd_bps = float(ab.loc["05_upgraded_v2", "max_drawdown_bps"]) if "05_upgraded_v2" in ab.index else float(ts["v2_drawdown"].min() * 1e4)
    naive_dd_bps = float(ab.loc["01_naive_2leg", "max_drawdown_bps"]) if "01_naive_2leg" in ab.index else float(ts["naive_drawdown"].min() * 1e4)
    legacy_dd_bps = float(ab.loc["00_legacy_v1_honest", "max_drawdown_bps"]) if "00_legacy_v1_honest" in ab.index else float(ts["legacy_drawdown"].min() * 1e4)
    legacy_trades = int(ab.loc["00_legacy_v1_honest", "n_trades"]) if "00_legacy_v1_honest" in ab.index else 0
    dd_cut_pct = (1.0 - abs(v2_dd_bps) / abs(naive_dd_bps)) * 100.0 if abs(naive_dd_bps) > 0 else 0.0

    es95_note = ""
    if boot_path.exists():
        boot = pd.read_csv(boot_path)
        row = boot[
            (boot["dataset_id"] == "bybit_svb_depeg_2023_1m")
            & (boot["comparison"] == "05_upgraded_v2_vs_01_naive_2leg")
        ]
        if not row.empty:
            r = row.iloc[0]
            es95_note = (
                f"\nΔES95 (v2 − naive): +{r['delta_es95_bps']:.2f} bps "
                f"[+{r['delta_es95_ci_low_bps']:.2f}, +{r['delta_es95_ci_high_bps']:.2f}]"
            )

    depeg_mask = ts["depeg_flag"].astype(bool).to_numpy()
    stress_only_mask = (ts["regime"].astype(str).eq("stress") & ~ts["depeg_flag"].astype(bool)).to_numpy()

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(12.8, 8.6),
        sharex=True,
        gridspec_kw={"height_ratios": [1.25, 0.95, 1.05], "hspace": 0.16},
        dpi=style.dpi,
    )

    # Panel A: Raw premium vs causal cross-asset FX factor
    ax = axes[0]
    _shade_regime_spans(ax, ts.index, depeg_mask, color=PALETTE["crimson"], alpha=0.10, label="Layer-1 Depeg Risk-Off Gate")
    ax.plot(ts.index, ts["p_raw_bps"], color=PALETTE["slate"], lw=1.1, alpha=0.85, label="Raw BTCUSDC/BTCUSDT Premium ($p_{\\mathrm{raw}}$)")
    ax.plot(ts.index, ts["fx_hat_bps"], color=PALETTE["navy"], lw=1.35, label="Causal Cross-Asset FX Factor ($\\hat{f}_{\\mathrm{FX}}$)")
    ax.axhline(0.0, color=PALETTE["zero"], lw=0.75, alpha=0.7)
    peak_ts = ts["p_raw_bps"].idxmax()
    peak_val = float(ts.loc[peak_ts, "p_raw_bps"])
    ax.annotate(
        f"SVB Peak Depeg: +{peak_val:,.0f} bps\n({peak_ts.strftime('%b %d %H:%M UTC')})",
        xy=(peak_ts, peak_val),
        xytext=(peak_ts + timedelta(hours=30), peak_val - 220),
        fontsize=8.5,
        fontweight="bold",
        color=PALETTE["crimson"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["crimson"], "lw": 1.1, "connectionstyle": "arc3,rad=-0.12"},
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "white", "edgecolor": PALETTE["crimson"], "alpha": 0.96},
    )
    ax.set_ylim(-120.0, peak_val * 1.15)
    ax.set_ylabel("Premium / FX (bps)")
    ax.set_title("A. Raw Quote Premium vs Causal Cross-Asset Stablecoin FX Factor (Bybit Spot, 1m)", loc="left", pad=6)
    ax.grid(True, alpha=0.7)
    ax.legend(loc="upper left", ncol=1)
    _despine(ax)

    # Panel B: Zoomed idiosyncratic basis + causal regime gating
    ax = axes[1]
    _shade_regime_spans(ax, ts.index, depeg_mask, color=PALETTE["crimson"], alpha=0.10, label="Depeg Risk-Off (Flat)")
    _shade_regime_spans(ax, ts.index, stress_only_mask, color=PALETTE["amber"], alpha=0.13, label="Stress Regime (Half Size)")
    ax.plot(ts.index, ts["basis_dislocation_bps"], color=PALETTE["teal"], lw=0.95, label="Causal Kalman Idiosyncratic Basis ($\\hat{u}_{\\mathrm{BTC}}$)")
    ax.axhline(0.0, color=PALETTE["zero"], lw=0.75, alpha=0.7)
    ax.set_ylim(-105.0, 115.0)
    ax.set_ylabel("Idiosyncratic Basis (bps)")
    ax.set_title("B. Zoomed Idiosyncratic Basis Dislocation & Causal Circuit-Breaker Regimes", loc="left", pad=6)
    ax.grid(True, alpha=0.7)
    ax.legend(loc="upper left", ncol=3)
    _despine(ax)

    # Panel C: Tradeable 2-leg USD-numeraire Drawdown
    ax = axes[2]
    _shade_regime_spans(ax, ts.index, depeg_mask, color=PALETTE["crimson"], alpha=0.08)
    dd_naive = ts["naive_drawdown"] * 1e4
    dd_v2 = ts["v2_drawdown"] * 1e4
    ax.fill_between(ts.index, dd_naive, dd_v2, color=PALETTE["crimson"], alpha=0.12, label="Avoided Tail Drawdown")
    ax.plot(ts.index, dd_naive, color=PALETTE["slate"], lw=1.25, ls="--", label=f"Naive 2-Leg (MaxDD {naive_dd_bps:,.1f} bps)")
    ax.plot(ts.index, dd_v2, color=PALETTE["navy"], lw=1.7, label=f"Upgraded v2 (MaxDD {v2_dd_bps:,.1f} bps)")
    ax.axhline(0.0, color=PALETTE["zero"], lw=0.75, alpha=0.7)
    ax.set_ylim(min(naive_dd_bps * 1.12, -1500.0), 80.0)
    ax.set_ylabel("Drawdown (bps)")
    ax.set_xlabel("UTC Timestamp (March 2023 SVB USDC Depeg Episode)")
    ax.set_title("C. Tradeable 2-Leg USD-Numeraire Drawdown (1-Bar Execution Delay, Realistic Spot Costs)", loc="left", pad=6)
    ax.grid(True, alpha=0.7)
    ax.legend(loc="lower right")
    ax.text(
        0.015,
        0.08,
        f"MaxDD Cut vs Naive: {dd_cut_pct:.1f}%\n"
        f"({naive_dd_bps:,.1f} → {v2_dd_bps:,.1f} bps)"
        f"{es95_note.replace(' (v2 − naive)', '')}\n"
        f"Legacy v1: {legacy_dd_bps:,.1f} bps ({legacy_trades:,} trades)",
        transform=ax.transAxes,
        fontsize=8.0,
        color=PALETTE["ink"],
        ha="left",
        va="bottom",
        bbox={"boxstyle": "round,pad=0.36", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "alpha": 0.96},
    )
    _format_time_axis(ax, fmt="%b %d\n00:00", daily=True)
    _despine(ax)

    fig.suptitle(
        "SVB Stablecoin Depeg (Mar 2023): Factor Decomposition & Causal Risk-Off Drawdown Control",
        fontsize=12.8,
        fontweight="bold",
        color=PALETTE["ink"],
        y=0.995,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=style.dpi, pil_kwargs={"optimize": True, "compress_level": 9})
    plt.close(fig)
    return output_path


def plot_fig2_walkforward_oos_equity(
    tables_dir: Path,
    output_path: Path,
    style: PlotStyle = PlotStyle(),
) -> Path:
    """Figure 2: 9-Month Purged & Embargoed Monthly Walk-Forward OOS Equity, Drawdown & Monthly Returns."""
    _apply_style(style)
    ret_path = tables_dir / "walkforward_oos_returns.parquet"
    folds_path = tables_dir / "walkforward_folds.csv"
    summary_path = tables_dir / "walkforward_oos_summary.csv"
    boot_path = tables_dir / "walkforward_oos_bootstrap.csv"
    for p in (ret_path, folds_path, summary_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing walk-forward table: {p}")

    rets = pd.read_parquet(ret_path).sort_index().astype(np.float64)
    folds = pd.read_csv(folds_path)
    summary = pd.read_csv(summary_path).set_index("strategy")
    boot = pd.read_csv(boot_path).set_index("comparison") if boot_path.exists() else pd.DataFrame()

    # Exact compounding equity and drawdown in float64, resampled to 1h for crisp rendering
    eq_v2_full = (1.0 + rets["upgraded_v2_wf_oos"]).cumprod()
    eq_nv_full = (1.0 + rets["naive_2leg_oos"]).cumprod()
    dd_v2_full = (eq_v2_full / eq_v2_full.cummax() - 1.0) * 1e4
    dd_nv_full = (eq_nv_full / eq_nv_full.cummax() - 1.0) * 1e4

    # Resample hourly while preserving true extremes for drawdown
    cum_v2_1h = ((eq_v2_full - 1.0) * 1e4).resample("1h").last().dropna()
    cum_nv_1h = ((eq_nv_full - 1.0) * 1e4).resample("1h").last().dropna()
    dd_v2_1h = dd_v2_full.resample("1h").min().dropna()
    dd_nv_1h = dd_nv_full.resample("1h").min().dropna()

    # Re-scale final point smoothly by tiny float32 drift (~0.5 bps) only if needed? No — keep exact raw curve & label exact float64 table stats.
    v2_s = summary.loc["upgraded_v2_wf_oos"]
    nv_s = summary.loc["naive_2leg_oos"]
    lg_s = summary.loc["legacy_v1_honest_oos"]

    fig = plt.figure(figsize=(12.8, 8.8), dpi=style.dpi)
    gs = gridspec.GridSpec(3, 1, height_ratios=[1.55, 0.72, 1.05], hspace=0.34, figure=fig)

    # Panel A: Cumulative OOS Return
    ax1 = fig.add_subplot(gs[0])
    ax1.axhline(0.0, color=PALETTE["zero"], lw=0.8, alpha=0.75)
    ax1.plot(cum_nv_1h.index, cum_nv_1h.values, color=PALETTE["slate"], lw=1.35, ls="--", label=f"Naive 2-Leg OOS (+{nv_s['cum_return_bps']:.1f} bps)")
    ax1.plot(cum_v2_1h.index, cum_v2_1h.values, color=PALETTE["navy"], lw=1.85, label=f"Upgraded v2 Walk-Forward OOS (+{v2_s['cum_return_bps']:.1f} bps)")
    ax1.fill_between(cum_v2_1h.index, 0.0, cum_v2_1h.values, where=cum_v2_1h.values >= 0, color=PALETTE["navy"], alpha=0.07)

    # Fold boundaries
    for month_str in folds["test_month"].iloc[1:]:
        b_ts = pd.Timestamp(f"{month_str}-01", tz="UTC")
        ax1.axvline(b_ts, color="#CBD5E1", lw=0.7, ls=":", zorder=0)

    es95_line = ""
    if "wf_oos_v2_vs_naive" in boot.index:
        b = boot.loc["wf_oos_v2_vs_naive"]
        es95_line = (
            f"ΔSR = +{b['delta_sharpe_ann']:.2f} [{b['delta_sharpe_ci_low']:.2f}, +{b['delta_sharpe_ci_high']:.2f}] "
            f"(P>0: {b['delta_sharpe_p_gt0']*100:.1f}%)  |  "
            f"ΔES95 = {b['delta_es95_bps']:+.2f} bps [{b['delta_es95_ci_low_bps']:+.2f}, {b['delta_es95_ci_high_bps']:+.2f}]"
        )
    if "wf_oos_v2_vs_naive_same_exposure" in boot.index:
        b = boot.loc["wf_oos_v2_vs_naive_same_exposure"]
        es95_line += (
            f"\nAt v2's average exposure: ΔES95 = {b['delta_es95_bps']:+.2f} bps "
            f"[{b['delta_es95_ci_low_bps']:+.2f}, {b['delta_es95_ci_high_bps']:+.2f}]"
        )

    stats_text = (
        f"Upgraded v2 (OOS, 9 folds / 78,624 5m bars):  CumRet +{v2_s['cum_return_bps']:.1f} bps  |  MaxDD {v2_s['max_drawdown_bps']:.1f} bps\n"
        f"Ann Sharpe +{v2_s['sharpe_ann']:.2f} ± {v2_s['se_sharpe_ann']:.2f} (Lo p={v2_s['p_value_lo']:.2f})  |  "
        f"PSR {v2_s['psr']:.3f}  |  DSR (M={int(v2_s['n_trials_adjusted'])}) {v2_s['dsr']:.3f}\n"
        f"{es95_line}\n"
        f"Legacy v1 (honest 2-leg OOS): {lg_s['cum_return_bps']:,.1f} bps (full wipeout; excluded from y-axis)"
    )
    ax1.text(
        0.015,
        0.96,
        stats_text,
        transform=ax1.transAxes,
        fontsize=8.0,
        color=PALETTE["ink"],
        va="top",
        bbox={"boxstyle": "round,pad=0.38", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "alpha": 0.96},
    )
    ax1.set_ylim(-18.0, max(float(cum_v2_1h.max()) * 1.48, 102.0))
    ax1.set_ylabel("Cumulative Return (bps)")
    ax1.set_title("A. Binance USD-M cumulative return (5 min delay, 8h funding, assumed 1 bp per leg per side plus spread and impact)", loc="left", pad=6)
    ax1.grid(True, alpha=0.7)
    ax1.legend(loc="lower right")
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    _despine(ax1)

    # Panel B: OOS Drawdown
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax2.axhline(0.0, color=PALETTE["zero"], lw=0.75, alpha=0.75)
    ax2.fill_between(dd_nv_1h.index, dd_nv_1h.values, 0.0, color=PALETTE["slate"], alpha=0.14)
    ax2.plot(dd_nv_1h.index, dd_nv_1h.values, color=PALETTE["slate"], lw=1.15, ls="--", label=f"Naive DD (min {nv_s['max_drawdown_bps']:.1f} bps)")
    ax2.fill_between(dd_v2_1h.index, dd_v2_1h.values, 0.0, color=PALETTE["navy"], alpha=0.16)
    ax2.plot(dd_v2_1h.index, dd_v2_1h.values, color=PALETTE["navy"], lw=1.4, label=f"Upgraded v2 DD (min {v2_s['max_drawdown_bps']:.1f} bps)")
    ax2.set_ylim(min(float(dd_nv_1h.min()), float(dd_v2_1h.min())) * 1.20, 4.0)
    ax2.set_ylabel("Drawdown (bps)")
    ax2.set_title("B. Out-of-Sample Underwater Drawdown", loc="left", pad=5)
    ax2.grid(True, alpha=0.7)
    ax2.legend(loc="lower left", ncol=2)
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    _despine(ax2)

    # Panel C: Per-Month OOS Return Bars
    ax3 = fig.add_subplot(gs[2])
    x = np.arange(len(folds))
    width = 0.37
    nv_m = folds["oos_naive_return_bps"].to_numpy(dtype=float)
    v2_m = folds["oos_v2_return_bps"].to_numpy(dtype=float)

    bars_nv = ax3.bar(x - width / 2, nv_m, width, color=PALETTE["slate"], alpha=0.78, label="Naive 2-Leg")
    bars_v2 = ax3.bar(x + width / 2, v2_m, width, color=PALETTE["navy"], alpha=0.92, label="Upgraded v2 (Walk-Forward)")
    ax3.axhline(0.0, color=PALETTE["zero"], lw=0.85)

    for bar, val in zip(bars_v2, v2_m, strict=True):
        if abs(val) < 0.05:
            ax3.text(bar.get_x() + bar.get_width() / 2, 1.0, "flat", ha="center", va="bottom", fontsize=7.5, color=PALETTE["muted"], style="italic")
        else:
            va = "bottom" if val >= 0 else "top"
            dy = 0.8 if val >= 0 else -0.9
            ax3.text(bar.get_x() + bar.get_width() / 2, val + dy, f"{val:+.1f}", ha="center", va=va, fontsize=7.6, color=PALETTE["navy"], fontweight="bold")
    for bar, val in zip(bars_nv, nv_m, strict=True):
        va = "bottom" if val >= 0 else "top"
        dy = 0.8 if val >= 0 else -0.9
        ax3.text(bar.get_x() + bar.get_width() / 2, val + dy, f"{val:+.1f}", ha="center", va=va, fontsize=7.2, color=PALETTE["muted"])

    ax3.set_xticks(x)
    ax3.set_xticklabels(folds["test_month"].tolist())
    y_lo = min(nv_m.min(), v2_m.min()) - 6.5
    y_hi = max(nv_m.max(), v2_m.max()) + 7.5
    ax3.set_ylim(y_lo, y_hi)
    ax3.set_ylabel("Monthly Return (bps)")
    ax3.set_xlabel("Out-of-Sample Test Month (Purged Expanding Window, 24h Embargo, Train-Only 36-Combo Selection)")
    n_active = int((np.abs(v2_m) >= 0.05).sum())
    n_positive = int((v2_m >= 0.05).sum())
    ax3.set_title(f"C. Monthly Out-of-Sample Return Comparison (v2 Positive in {n_positive} of {n_active} Active Months)", loc="left", pad=6)
    ax3.grid(axis="y", alpha=0.7)
    ax3.legend(loc="upper left", ncol=2)
    _despine(ax3)

    fig.suptitle(
        "Purged & Embargoed 9-Month Expanding-Window Walk-Forward Out-of-Sample Performance",
        fontsize=12.6,
        fontweight="bold",
        color=PALETTE["ink"],
        y=0.992,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=style.dpi, pil_kwargs={"optimize": True, "compress_level": 9})
    plt.close(fig)
    return output_path


def plot_fig3_ablation_and_stress(
    tables_dir: Path,
    output_path: Path,
    style: PlotStyle = PlotStyle(),
) -> Path:
    """Figure 3: Compare the two-leg baseline, depeg gate alone and full v2."""
    _apply_style(style)
    ab_path = tables_dir / "study_ablation_metrics.csv"
    if not ab_path.exists():
        raise FileNotFoundError(f"Missing ablation table: {ab_path}")
    ab = pd.read_csv(ab_path)
    if "bybit_svb_depeg_2023_1m" not in set(ab["dataset_id"]):
        raise FileNotFoundError(f"No bybit_svb_depeg_2023_1m rows in {ab_path}")

    variant_labels = {
        "01_naive_2leg": "Baseline",
        "02_plus_depeg_gate": "Baseline +\ndepeg gate",
        "05_upgraded_v2": "Full v2",
    }
    order = list(variant_labels)
    b12 = ab[ab["dataset_id"] == "binance_usdm_2024_2025_5m"].set_index("variant").loc[order]

    fig = plt.figure(figsize=(14.4, 6.4), dpi=style.dpi)
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.18, 1.0], wspace=0.26, figure=fig)

    # Use the same portfolio and ordering for the annual panel and the depeg.
    ax_l = fig.add_subplot(outer[0])
    y = np.arange(len(b12))
    h = 0.21
    net = b12["cum_return_bps"].to_numpy(dtype=float)
    fund = b12["funding_pnl_bps"].to_numpy(dtype=float)
    mdd = b12["max_drawdown_bps"].to_numpy(dtype=float)

    ax_l.axvline(0.0, color=PALETTE["zero"], lw=0.9)
    b_net = ax_l.barh(y - h, net, h, color=PALETTE["navy"], alpha=0.92, label="Net Cum Return (bps)")
    b_fnd = ax_l.barh(y, fund, h, color=PALETTE["teal"], alpha=0.85, label="Funding Carry PnL (bps)")
    b_mdd = ax_l.barh(y + h, mdd, h, color=PALETTE["crimson"], alpha=0.72, label="Max Drawdown (bps)")

    for bar, val in zip(b_net, net, strict=True):
        ha = "left" if val >= 0 else "right"
        dx = 1.6 if val >= 0 else -1.6
        ax_l.text(val + dx, bar.get_y() + bar.get_height() / 2, f"{val:+.1f}", va="center", ha=ha, fontsize=7.6, color=PALETTE["navy"], fontweight="bold")
    for bar, val in zip(b_fnd, fund, strict=True):
        ha = "left" if val >= 0 else "right"
        dx = 1.6 if val >= 0 else -1.6
        ax_l.text(val + dx, bar.get_y() + bar.get_height() / 2, f"{val:+.1f}", va="center", ha=ha, fontsize=7.3, color=PALETTE["teal"])
    for bar, val in zip(b_mdd, mdd, strict=True):
        ax_l.text(val - 1.6, bar.get_y() + bar.get_height() / 2, f"{val:.1f}", va="center", ha="right", fontsize=7.3, color=PALETTE["crimson"])

    ax_l.set_yticks(y)
    ax_l.set_yticklabels(list(variant_labels.values()))
    ax_l.invert_yaxis()
    ax_l.set_xlim(-78.0, 36.0)
    ax_l.set_xlabel("Basis Points (bps)")
    ax_l.set_title("A. Binance USD-M over 12 months (fixed rules, 5 min)", loc="left", pad=26)
    ax_l.grid(axis="x", alpha=0.7)
    ax_l.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=3, fontsize=7.9, frameon=True)
    _despine(ax_l)

    # Right Side: 2 stacked sub-panels for 1m Stress Episodes (separated by scale so zero 1-pixel slivers!)
    right_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1], height_ratios=[1.15, 0.95], hspace=0.42)

    # Right-Top: Binance 1m Stress Episodes (March 2024 Vol & Yen Unwind 2024)
    ax_rt = fig.add_subplot(right_gs[0])
    stress_bin = [
        ("binance_march_vol_2024_1m", "March 2024 Vol\n(Binance 1m, 6d)"),
        ("binance_yen_unwind_2024_1m", "Yen Unwind Aug 2024\n(Binance 1m, 7d)"),
    ]
    x_pos = np.arange(len(stress_bin))
    w = 0.20
    nv_ret, v2_ret, nv_dd, v2_dd = [], [], [], []
    nv_sr, v2_sr = [], []
    for ds, _ in stress_bin:
        sub = ab[ab["dataset_id"] == ds].set_index("variant")
        nv_ret.append(float(sub.loc["01_naive_2leg", "cum_return_bps"]))
        v2_ret.append(float(sub.loc["05_upgraded_v2", "cum_return_bps"]))
        nv_dd.append(float(sub.loc["01_naive_2leg", "max_drawdown_bps"]))
        v2_dd.append(float(sub.loc["05_upgraded_v2", "max_drawdown_bps"]))
        nv_sr.append(float(sub.loc["01_naive_2leg", "sharpe_ann"]))
        v2_sr.append(float(sub.loc["05_upgraded_v2", "sharpe_ann"]))

    ax_rt.axhline(0.0, color=PALETTE["zero"], lw=0.85)
    b1 = ax_rt.bar(x_pos - 1.5 * w, nv_ret, w, color=PALETTE["slate"], alpha=0.82, label="Baseline return")
    b2 = ax_rt.bar(x_pos - 0.5 * w, v2_ret, w, color=PALETTE["navy"], alpha=0.92, label="v2 return")
    b3 = ax_rt.bar(x_pos + 0.5 * w, nv_dd, w, color="#FCA5A5", edgecolor=PALETTE["crimson"], lw=0.8, label="Baseline MaxDD")
    b4 = ax_rt.bar(x_pos + 1.5 * w, v2_dd, w, color=PALETTE["teal"], alpha=0.82, label="v2 MaxDD")

    for bars, col in ((b1, PALETTE["muted"]), (b2, PALETTE["navy"]), (b3, PALETTE["crimson"]), (b4, PALETTE["teal"])):
        for bar in bars:
            val = bar.get_height()
            va = "bottom" if val >= 0 else "top"
            dy = 1.2 if val >= 0 else -1.4
            ax_rt.text(bar.get_x() + bar.get_width() / 2, val + dy, f"{val:+.1f}", ha="center", va=va, fontsize=7.4, color=col, fontweight="bold")

    # Sharpe annotations at top of each episode group
    for idx_ep in range(len(stress_bin)):
        ax_rt.text(
            x_pos[idx_ep],
            14.0,
            f"Ann SR: {nv_sr[idx_ep]:+.2f} → {v2_sr[idx_ep]:+.2f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color=PALETTE["ink"],
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
        )

    ax_rt.set_xticks(x_pos)
    ax_rt.set_xticklabels([lbl for _, lbl in stress_bin])
    ax_rt.set_ylim(-68.0, 25.0)
    ax_rt.set_ylabel("Basis Points (bps)")
    ax_rt.set_title("B. Binance stress episodes (1 min)", loc="left", pad=8)
    ax_rt.grid(axis="y", alpha=0.7)
    ax_rt.legend(loc="lower left", ncol=2, fontsize=7.6)
    _despine(ax_rt)

    # Right-Bottom: SVB Depeg 2023 Dedicated Scale
    ax_rb = fig.add_subplot(right_gs[1])
    svb = ab[ab["dataset_id"] == "bybit_svb_depeg_2023_1m"].set_index("variant")
    svb_cats = list(variant_labels.values())
    svb_dd = svb.loc[order, "max_drawdown_bps"].to_numpy(dtype=float)
    svb_colors = [PALETTE["slate"], PALETTE["teal"], PALETTE["navy"]]
    y_svb = np.arange(len(svb_cats))
    bars_svb = ax_rb.barh(y_svb, svb_dd, height=0.52, color=svb_colors, alpha=0.88)
    ax_rb.axvline(0.0, color=PALETTE["zero"], lw=0.85)
    for bar, val in zip(bars_svb, svb_dd, strict=True):
        ax_rb.text(val - 25.0, bar.get_y() + bar.get_height() / 2, f"{val:,.1f} bps", va="center", ha="right", fontsize=8.0, fontweight="bold", color=PALETTE["ink"])
    ax_rb.set_yticks(y_svb)
    ax_rb.set_yticklabels(svb_cats)
    ax_rb.invert_yaxis()
    ax_rb.set_xlim(-1850.0, 40.0)
    ax_rb.set_xlabel("Max Drawdown (bps)")
    ax_rb.set_title("C. USDC depeg in March 2023 (Bybit spot, 1 min)", loc="left", pad=6)
    ax_rb.grid(axis="x", alpha=0.7)
    _despine(ax_rb)

    fig.suptitle(
        "Two-leg BTC spread across the full year and three stress episodes",
        fontsize=12.6,
        fontweight="bold",
        color=PALETTE["ink"],
        y=0.995,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=style.dpi, pil_kwargs={"optimize": True, "compress_level": 9})
    plt.close(fig)
    return output_path


def plot_fig4_fee_latency_capacity(
    tables_dir: Path,
    output_path: Path,
    style: PlotStyle = PlotStyle(),
) -> Path:
    """Figure 4: Fee Capacity Frontier and Execution Latency Decay (12m Binance USD-M 5m)."""
    _apply_style(style)
    fl_path = tables_dir / "fee_latency_sensitivity.csv"
    if not fl_path.exists():
        raise FileNotFoundError(f"Missing sensitivity table: {fl_path}")
    fl = pd.read_csv(fl_path)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=style.dpi, gridspec_kw={"wspace": 0.24})

    # Left: Fee sensitivity at 1-bar (5m) execution delay
    d1 = fl[fl["execution_delay_bars"] == 1].copy()
    v2_fee = d1[d1["strategy"] == "upgraded_v2"].sort_values("fee_bps_per_leg")
    nv_fee = d1[d1["strategy"] == "naive_2leg"].sort_values("fee_bps_per_leg")

    ax1.axhspan(0.0, 260.0, color=PALETTE["teal"], alpha=0.04, zorder=0)
    ax1.axhline(0.0, color=PALETTE["zero"], lw=0.9)
    ax1.plot(nv_fee["fee_bps_per_leg"], nv_fee["cum_return_bps"], color=PALETTE["slate"], lw=1.7, ls="--", marker="s", ms=6, label="Baseline (41 trades)")
    ax1.plot(v2_fee["fee_bps_per_leg"], v2_fee["cum_return_bps"], color=PALETTE["navy"], lw=2.1, marker="o", ms=6.5, label="v2 (cost-aware entry)")

    # Label the trades selected at each assumed fee.
    offsets = {0.0: (-6, -7), 0.5: (0, -30), 1.0: (10, 28), 2.0: (6, 14), 4.0: (-4, 16)}
    for _, row in v2_fee.iterrows():
        fee = float(row["fee_bps_per_leg"])
        ret = float(row["cum_return_bps"])
        ntr = int(row["n_trades"])
        dx, dy = offsets.get(fee, (0, 10))
        ha = "right" if fee in (0.0, 4.0) else "center"
        lbl = f"{ret:+.1f} bps\n({ntr} trades)"
        ax1.annotate(
            lbl,
            xy=(fee, ret),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.6,
            color=PALETTE["navy"],
            fontweight="bold" if fee in (2.0, 4.0) else "normal",
            ha=ha,
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.78},
        )

    # Highlight the baseline at higher fees.
    for fee_mark in (2.0, 4.0):
        sub = nv_fee[nv_fee["fee_bps_per_leg"] == fee_mark]
        if not sub.empty:
            val = float(sub.iloc[0]["cum_return_bps"])
            ax1.annotate(
                f"Baseline {val:+.1f} bps",
                xy=(fee_mark, val),
                xytext=(-10, -2) if fee_mark == 4.0 else (10, 4),
                textcoords="offset points",
                fontsize=7.8,
                color=PALETTE["crimson"],
                fontweight="bold",
                ha="right" if fee_mark == 4.0 else "left",
            )

    ax1.set_xticks([0.0, 0.5, 1.0, 2.0, 4.0])
    ax1.set_xlim(-1.0, 4.3)
    ax1.set_ylim(-515.0, 245.0)
    ax1.set_xlabel("Assumed fee (bps per leg per side)")
    ax1.set_ylabel("12-Month Cumulative Return (bps)")
    ax1.set_title("A. Fee sensitivity at a five-minute delay", loc="left", pad=8)
    ax1.grid(True, alpha=0.7)
    ax1.legend(loc="lower left")
    _despine(ax1)

    # Right: Latency Decay curves
    ax2.axhline(0.0, color=PALETTE["zero"], lw=0.9)
    specs = [
        ("upgraded_v2", 0.0, PALETTE["teal"], "-", "o", "v2 — 0 bps"),
        ("upgraded_v2", 1.0, PALETTE["navy"], "-", "s", "v2 — 1 bp"),
        ("upgraded_v2", 2.0, PALETTE["amber"], "-", "^", "v2 — 2 bps"),
        ("naive_2leg", 1.0, PALETTE["slate"], "--", "D", "Baseline — 1 bp"),
    ]
    for strat, fee_val, color, ls, mk, label in specs:
        sub = fl[(fl["strategy"] == strat) & (fl["fee_bps_per_leg"] == fee_val)].sort_values("delay_minutes")
        if sub.empty:
            continue
        ax2.plot(sub["delay_minutes"], sub["cum_return_bps"], color=color, lw=1.9 if strat == "upgraded_v2" else 1.4, ls=ls, marker=mk, ms=6, label=label)
        # Label endpoints cleanly without overlaps
        r0 = sub.iloc[0]
        r1 = sub.iloc[-1]
        end_offsets = {
            ("upgraded_v2", 0.0): (6, 4, "left"),
            ("upgraded_v2", 2.0): (6, -10, "left"),
            ("upgraded_v2", 1.0): (6, -10, "left"),
            ("naive_2leg", 1.0): (6, 4, "left"),
        }
        dx1, dy1, ha1 = end_offsets.get((strat, fee_val), (6, 0, "left"))
        ax2.annotate(f"{r0['cum_return_bps']:+.1f}", xy=(r0["delay_minutes"], r0["cum_return_bps"]), xytext=(-6, 0), textcoords="offset points", fontsize=7.6, color=color, fontweight="bold", ha="right", va="center")
        ax2.annotate(f"{r1['cum_return_bps']:+.1f}", xy=(r1["delay_minutes"], r1["cum_return_bps"]), xytext=(dx1, dy1), textcoords="offset points", fontsize=7.6, color=color, fontweight="bold", ha=ha1)

    ax2.set_xticks([0, 5, 10, 25])
    ax2.set_xticklabels(["0m\n(0 bars)", "5m\n(1 bar)", "10m\n(2 bars)", "25m\n(5 bars)"])
    ax2.set_xlim(-5.0, 29.8)
    ax2.set_ylim(-75.0, 275.0)
    ax2.set_xlabel("Execution Delay")
    ax2.set_ylabel("12-Month Cumulative Return (bps)")
    ax2.set_title("B. Execution delay by assumed fee per leg per side", loc="left", pad=8)
    ax2.grid(True, alpha=0.7)
    ax2.legend(loc="upper right", fontsize=8.0)
    _despine(ax2)

    fig.suptitle(
        "Binance USD-M over 12 months including spread and market impact",
        fontsize=12.5,
        fontweight="bold",
        color=PALETTE["ink"],
        y=0.995,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=style.dpi, pil_kwargs={"optimize": True, "compress_level": 9})
    plt.close(fig)
    return output_path


def plot_fig5_regime_diagnostics(
    tables_dir: Path,
    output_path: Path,
    style: PlotStyle = PlotStyle(),
) -> Path:
    """Figure 5: Multi-layer causal regime, self-excitation (Hawkes/INGARCH), and clean position trace on Yen Unwind 2024."""
    _apply_style(style)
    ts_path = tables_dir / "binance_yen_unwind_2024_1m" / "timeseries.parquet"
    ab_path = tables_dir / "binance_yen_unwind_2024_1m" / "ablation_metrics.csv"
    if not ts_path.exists():
        raise FileNotFoundError(f"Missing timeseries parquet: {ts_path}")

    ts = pd.read_parquet(ts_path).sort_index()
    ab = pd.read_csv(ab_path).set_index("variant") if ab_path.exists() else pd.DataFrame()
    summary_path = tables_dir / "study_summary.json"
    hawkes_fit_pct: float | None = None
    if summary_path.exists():
        summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
        se_diag = summary_data.get("self_excitation_diagnostics", {}).get("binance_yen_unwind_2024_1m", {})
        if "hawkes_fit_ok_ratio" in se_diag and se_diag["hawkes_fit_ok_ratio"] is not None:
            hawkes_fit_pct = float(se_diag["hawkes_fit_ok_ratio"]) * 100.0
    if hawkes_fit_pct is None:
        hawkes_fit_pct = float(ts["hawkes_n"].notna().mean()) * 100.0
    stress_mask = ts["regime"].astype(str).eq("stress").to_numpy()

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(13.2, 9.6),
        sharex=True,
        gridspec_kw={"height_ratios": [1.15, 1.0, 1.0, 0.85], "hspace": 0.20},
        dpi=style.dpi,
    )

    # Panel A: Causal Kalman Basis Dislocation
    ax = axes[0]
    _shade_regime_spans(ax, ts.index, stress_mask, color=PALETTE["amber"], alpha=0.18, label="Layer-2 Causal Stress Regime")
    ax.plot(ts.index, ts["p_raw_bps"], color=PALETTE["slate"], lw=0.85, alpha=0.55, label="Raw Premium ($p_{\\mathrm{raw}}$)")
    ax.plot(ts.index, ts["basis_dislocation_bps"], color=PALETTE["navy"], lw=1.15, label="Kalman Idiosyncratic Dislocation ($\\hat{u}_{\\mathrm{BTC}}$)")
    ax.axhline(0.0, color=PALETTE["zero"], lw=0.75)
    ax.set_ylabel("Basis (bps)")
    ax.set_title("A. Raw Premium vs Causal Adaptive Kalman Dislocation (Binance USD-M 1m, Aug 2024 Yen Unwind)", loc="left", pad=5)
    ax.grid(True, alpha=0.7)
    ax.legend(loc="lower right", ncol=3)
    _despine(ax)

    # Panel B: Layer-2 EWMA Volatility Ratio & 2-State Markov Stress Prob
    ax = axes[1]
    _shade_regime_spans(ax, ts.index, stress_mask, color=PALETTE["amber"], alpha=0.14)
    l1 = ax.plot(ts.index, ts["vol_ratio"], color=PALETTE["navy"], lw=1.15, label="EWMA Vol Ratio (0.5h / 12h)")
    l2 = ax.axhline(2.25, color=PALETTE["navy_light"], lw=0.95, ls="--", label="Vol-Ratio Enter (2.25)")
    ax.set_ylabel("Vol Ratio", color=PALETTE["navy"])
    ax.tick_params(axis="y", colors=PALETTE["navy"])
    ax.set_ylim(0.35, max(float(ts["vol_ratio"].max()) * 1.42, 4.6))
    ax.grid(True, alpha=0.7)

    ax_r = ax.twinx()
    l3 = ax_r.plot(ts.index, ts["stress_prob"], color=PALETTE["crimson"], lw=1.0, alpha=0.82, label="2-State Markov P(stress)")
    l4 = ax_r.axhline(0.80, color=PALETTE["crimson"], lw=0.9, ls=":", alpha=0.85, label="Markov Enter (0.80)")
    ax_r.set_ylabel("Markov P(stress)", color=PALETTE["crimson"])
    ax_r.tick_params(axis="y", colors=PALETTE["crimson"])
    ax_r.set_ylim(-0.05, 1.55)
    ax_r.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_r.spines["top"].set_visible(False)
    ax.spines["top"].set_visible(False)

    lines = l1 + [l2] + l3 + [l4]
    labels = [ln.get_label() for ln in lines]
    ax.legend(lines, labels, loc="upper right", ncol=2, fontsize=8.0, framealpha=0.96)
    ax.set_title("B. Layer-2 Causal Regime Detectors (Volatility-Ratio Surge & 2-State Markov Filter)", loc="left", pad=5)

    # Panel C: Layer-3 Self-Exciting Branching Ratios (Bar-Unit Hawkes & INGARCH)
    ax = axes[2]
    _shade_regime_spans(ax, ts.index, stress_mask, color=PALETTE["amber"], alpha=0.14)
    ax.plot(ts.index, ts["hawkes_n"], color=PALETTE["teal"], lw=1.4, label=f"Bar-Unit Hawkes Branching Ratio ($n_t = \\alpha/\\beta$; {hawkes_fit_pct:.1f}% fit ok)")
    ax.plot(ts.index, ts["ingarch_n"], color=PALETTE["plum"], lw=1.4, ls="-.", label="Discrete INGARCH(1,1) Branching Ratio ($n_t = \\alpha / (1 - \\beta)$)")
    ax.axhline(0.65, color=PALETTE["amber"], lw=1.0, ls="--", label="Widen Threshold (0.65)")
    ax.axhline(0.85, color=PALETTE["crimson"], lw=1.0, ls=":", label="Risk-Off Threshold (0.85)")
    ax.set_ylim(0.0, 0.96)
    ax.set_ylabel("Branching Ratio $n_t$")
    ax.set_title("C. Layer-3 Stationary Self-Excitation Diagnostics ($n_t < 1$; Convergent but Sub-Threshold Here)", loc="left", pad=5)
    ax.grid(True, alpha=0.7)
    ax.legend(loc="upper right", ncol=2, fontsize=8.0)
    _despine(ax)

    # Panel D: Clean Hysteresis Position Trace
    ax = axes[3]
    _shade_regime_spans(ax, ts.index, stress_mask, color=PALETTE["amber"], alpha=0.14)
    ax.axhline(0.0, color=PALETTE["zero"], lw=0.75)
    ax.step(ts.index, ts["v2_pos"], where="post", color=PALETTE["navy"], lw=1.6, label="Upgraded v2 Position (Hysteresis Deadband)")
    ax.fill_between(ts.index, 0.0, ts["v2_pos"], step="post", color=PALETTE["navy"], alpha=0.14)
    ax.set_ylim(-1.22, 1.22)
    ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.set_ylabel("Position $q_t$\n(+1 Short / −1 Long Prem)")
    ax.set_xlabel("UTC Timestamp (Aug 2024 Yen Unwind Episode)")
    ntr = int(ab.loc["05_upgraded_v2", "n_trades"]) if "05_upgraded_v2" in ab.index else 0
    to_v2 = float(ab.loc["05_upgraded_v2", "turnover"]) if "05_upgraded_v2" in ab.index else 0.0
    to_lg = float(ab.loc["00_legacy_v1_honest", "turnover"]) if "00_legacy_v1_honest" in ab.index else 0.0
    ax.set_title(
        f"D. Cost-Aware Hysteresis Position Trace ({ntr} Trades, Turnover {to_v2:.1f} vs Legacy v1 {to_lg:,.0f}; Zero Sawtooth Chatter)",
        loc="left",
        pad=5,
    )
    ax.grid(True, alpha=0.7)
    ax.legend(loc="lower right")
    _format_time_axis(ax, fmt="%b %d\n00:00", daily=True)
    _despine(ax)

    fig.suptitle(
        "Regime Gating & Self-Excitation Diagnostics — August 2024 Yen Unwind (Binance USD-M 1m)",
        fontsize=12.6,
        fontweight="bold",
        color=PALETTE["ink"],
        y=0.995,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=style.dpi, pil_kwargs={"optimize": True, "compress_level": 9})
    plt.close(fig)
    return output_path


def plot_fig6_holdout(
    tables_dir: Path,
    output_path: Path,
    style: PlotStyle = PlotStyle(),
) -> Path:
    """Figure 6: Fixed rules after the development period, on BTC and on an equal-weight book of four pairs."""
    _apply_style(style)
    path = tables_dir / "holdout" / "daily_returns_bps.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing holdout table: {path}")
    daily = pd.read_csv(path, index_col="date_utc", parse_dates=True)
    cum = ((1.0 + daily / 1e4).cumprod() - 1.0) * 1e4

    rules = [
        ("naive_2leg", "Baseline", PALETTE["slate"], "--", 1.4),
        ("upgraded_v2", "v2", PALETTE["navy"], "-", 1.8),
        ("calibrated_edge", "Calibrated edge", PALETTE["amber"], "-", 1.8),
    ]
    panels = [("BTC", "A. BTC only"), ("book", "B. Equal-weight book of BTC, ETH, SOL and BNB")]
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), sharey=True, dpi=style.dpi, gridspec_kw={"wspace": 0.22})
    for ax, (pair, title) in zip(axes, panels, strict=True):
        ax.axhline(0.0, color=PALETTE["zero"], lw=0.9)
        final = cum[[f"{rule}/{pair}" for rule, *_ in rules]].iloc[-1]
        for rule, label, color, ls, lw in rules:
            curve = cum[f"{rule}/{pair}"]
            value = final[f"{rule}/{pair}"]
            ax.plot(curve.index, curve, color=color, lw=lw, ls=ls, label=label)
            # Move two end labels apart when the lines finish close together.
            close = final[(final - value).abs() < 25.0]
            dy = 0 if len(close) == 1 else (6 if value == close.max() else -6)
            ax.annotate(
                f"{value:+.0f}",
                xy=(curve.index[-1], value),
                xytext=(5, dy),
                textcoords="offset points",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color=PALETTE["ink"],
            )
        ax.set_title(title, loc="left", pad=6)
        ax.grid(True, alpha=0.7)
        _format_time_axis(ax, fmt="%b %Y", daily=False)
        _despine(ax)
    axes[0].set_ylabel("Cumulative net return (bps)")
    axes[0].legend(loc="lower left")
    fig.suptitle(
        "March 2025 to November 2026, after the period used to choose every rule (5 min delay, 1 bp per leg per side)",
        fontsize=12.0,
        fontweight="bold",
        color=PALETTE["ink"],
        y=0.99,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=style.dpi, pil_kwargs={"optimize": True, "compress_level": 9})
    plt.close(fig)
    return output_path


def generate_all_figures(
    tables_dir: str | Path = "reports/tables",
    output_dir: str | Path = "reports/figures",
    style: PlotStyle = PlotStyle(),
) -> dict[str, Path]:
    """Generate the study figures whose tables are present. A figure with a missing input keeps its current file."""
    tdir = Path(tables_dir)
    odir = Path(output_dir)
    odir.mkdir(parents=True, exist_ok=True)

    generators: list[tuple[str, Any, str]] = [
        ("fig1_svb_depeg_decomposition", plot_fig1_svb_depeg_decomposition, "fig1_svb_depeg_decomposition.png"),
        ("fig2_walkforward_oos_equity", plot_fig2_walkforward_oos_equity, "fig2_walkforward_oos_equity.png"),
        ("fig3_ablation_and_stress", plot_fig3_ablation_and_stress, "fig3_ablation_and_stress.png"),
        ("fig4_fee_latency_capacity", plot_fig4_fee_latency_capacity, "fig4_fee_latency_capacity.png"),
        ("fig5_regime_diagnostics", plot_fig5_regime_diagnostics, "fig5_regime_diagnostics.png"),
        ("fig6_holdout", plot_fig6_holdout, "fig6_holdout.png"),
    ]
    outputs: dict[str, Path] = {}
    for key, fn, filename in generators:
        try:
            outputs[key] = fn(tdir, odir / filename, style=style)
        except FileNotFoundError as exc:
            print(f"Skipped {key}: {exc}")
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate publication-grade study figures from reports/tables.")
    parser.add_argument("--tables-dir", default="reports/tables", help="Directory containing exported study tables.")
    parser.add_argument("--output-dir", default="reports/figures", help="Output directory for PNG figures.")
    parser.add_argument("--dpi", type=int, default=150, help="Output DPI for rendered figures.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = generate_all_figures(
        tables_dir=args.tables_dir,
        output_dir=args.output_dir,
        style=PlotStyle(dpi=args.dpi),
    )
    print(f"Generated {len(outputs)} figures in {args.output_dir}:")
    for name, path in outputs.items():
        print(f"  - {name}: {path} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
