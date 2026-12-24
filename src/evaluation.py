"""Zero-leakage evaluation suite: Before-vs-After, Ablation Waterfall, Purged
Expanding-Window Walk-Forward OOS, Fee/Latency Capacity, and Regime Attribution.

Structural guarantees:
- All strategies (naive, legacy_v1_honest, upgraded_v2, ablations) are evaluated
  on the EXACT SAME tradeable USD-numeraire backtester (src.backtest).
- Walk-forward parameter selection is structurally train-only (no oos_weight
  parameter exists), enforces a purge/embargo gap before each OOS test fold,
  runs the identical code path on train and test, and computes Deflated Sharpe
  Ratio (DSR) adjusting for the exact number of parameter trials M.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from itertools import product
from typing import Any

import numpy as np
import pandas as pd

from src.backtest import (
    BacktestConfig,
    build_trade_log,
    compute_funding_differential,
    compute_portfolio_one_way_cost_bps,
    run_tradeable_backtest,
)
from src.decomposition import DecompositionConfig, decompose_premium, infer_bar_minutes
from src.regimes import RegimeConfig, build_regime_frame
from src.stats import (
    deflated_sharpe_ratio,
    lo_sharpe_inference,
    max_drawdown_from_returns,
    periods_per_year_from_freq,
    probabilistic_sharpe_ratio,
    stationary_block_bootstrap_deltas,
)
from src.strategy import (
    CalibratedEdgeConfig,
    StrategyConfig,
    build_calibrated_edge_signals,
    build_naive_signals,
    build_strategy_signals,
    estimate_causal_ou_params,
)

# ---------------------------------------------------------------------------
# Faithful Legacy v1 Benchmark (Original Repo Logic, Honest Tradeable Accounting)
# ---------------------------------------------------------------------------

def build_legacy_v1_signals(
    decomp: pd.DataFrame,
    *,
    bar_freq: str | None = None,
    entry_k: float = 0.5,
    t_widen_q: float = 0.99,
    chi_widen_q: float = 0.99,
    widen_floor_size: float = 0.25,
    depeg_delta_log: float = 0.002,
    depeg_min_minutes: float = 5.0,
) -> pd.DataFrame:
    """Faithfully reproduce the original repo's v1 gating logic (m_t=p, entry_k=0.5,
    statmech T_t/chi_t expanding 99th widen quantiles, Widen->0.25 sawtooth)
    WITHOUT future look-ahead, for honest apples-to-apples Before-vs-After evaluation.
    """
    idx = decomp.index
    bar_minutes = infer_bar_minutes(idx, bar_freq=bar_freq)
    win_obs = max(4, math.ceil(60.0 / max(bar_minutes, 1e-6)))
    min_per = max(2, math.ceil(win_obs * 0.25))
    min_q = max(20, round(120.0 / max(bar_minutes, 1.0)))

    p_raw = pd.to_numeric(decomp["p_raw"], errors="coerce")
    fx_med = pd.to_numeric(decomp["fx_xsec"], errors="coerce")
    p_deb = (p_raw - fx_med).rename("p_deb")

    # Original robust_filter: rolling median + rolling MAD of (p - p_smooth)
    p_smooth = p_deb.rolling(win_obs, min_periods=min_per).median()
    sigma_hat = (1.4826 * (p_deb - p_smooth).abs().rolling(win_obs, min_periods=min_per).median()).clip(lower=1e-6)
    z_t = (p_deb - p_smooth) / sigma_hat

    # Original config.yaml:98 set m_t_source: "p" (raw debiased premium)
    m_t = p_deb
    T_t = np.sqrt(z_t.pow(2).rolling(win_obs, min_periods=min_per).mean())
    chi_t = m_t.rolling(win_obs, min_periods=min_per).var(ddof=0)

    # Original causal expanding widen quantiles (shifted by 1)
    t_thr = T_t.expanding(min_periods=min_q).quantile(t_widen_q).shift(1)
    chi_thr = chi_t.expanding(min_periods=min_q).quantile(chi_widen_q).shift(1)
    widen_flag = (T_t.ge(t_thr) | chi_t.ge(chi_thr)).fillna(False)

    # Original depeg flag: |fx_med| >= 0.002 for >= 5 minutes consecutive
    depeg_bars = max(1, math.ceil(depeg_min_minutes / max(bar_minutes, 1e-6)))
    depeg_flag = (
        fx_med.abs().ge(depeg_delta_log).rolling(depeg_bars, min_periods=depeg_bars).sum().ge(depeg_bars).fillna(False)
    )

    entry_thr = entry_k * T_t * sigma_hat
    trade_sig = m_t.abs().gt(entry_thr) & entry_thr.notna()

    # Original decision state + stateful sawtooth (Widen -> 0.25 floor while holding!)
    n = len(idx)
    m_arr = m_t.to_numpy(dtype=np.float64)
    dep_arr = depeg_flag.to_numpy(dtype=bool)
    wid_arr = widen_flag.to_numpy(dtype=bool)
    trd_arr = trade_sig.to_numpy(dtype=bool)

    pos = np.zeros(n, dtype=np.float64)
    action = np.full(n, "Widen", dtype=object)
    curr_sign = 0.0

    for t in range(n):
        if dep_arr[t]:
            dec = "Risk-Off"
        elif wid_arr[t]:
            dec = "Widen"
        elif trd_arr[t]:
            dec = "Trade"
        else:
            dec = "Widen"  # Original strategy defaulted all quiet bars to "Widen"
        action[t] = dec

        mi = m_arr[t]
        exited = False
        if curr_sign != 0.0 and (dec == "Risk-Off" or (math.isfinite(mi) and mi * curr_sign <= 0.0)):
            curr_sign = 0.0
            exited = True

        if (not exited) and dec == "Trade" and math.isfinite(mi) and mi != 0.0:
            sgn = 1.0 if mi > 0.0 else -1.0
            if curr_sign == 0.0 or curr_sign != sgn:
                curr_sign = sgn

        # Original _effective_stateful_size: full size (1.0) on Trade, 0.25 on Widen
        if curr_sign == 0.0:
            pos[t] = 0.0
        elif dec == "Widen":
            pos[t] = curr_sign * widen_floor_size
        else:
            pos[t] = curr_sign * 1.0

    return pd.DataFrame({"target_position": pos, "action": action}, index=idx)


# ---------------------------------------------------------------------------
# Regime-Conditioned Attribution
# ---------------------------------------------------------------------------

def compute_regime_attribution(
    trade_log: pd.DataFrame,
    regime: pd.Series,
    *,
    variant_name: str,
) -> pd.DataFrame:
    """Attribute bar counts, active ratio, gross/funding/cost/net PnL, and tail loss by regime."""
    reg = regime.reindex(trade_log.index).fillna("calm").astype(str)
    rows: list[dict[str, Any]] = []
    total_bars = max(len(trade_log), 1)
    for r_name in ("calm", "stress", "depeg"):
        mask = reg.eq(r_name)
        sub = trade_log.loc[mask]
        n_b = len(sub)
        if n_b == 0:
            continue
        active = (sub["pos_held"].abs() > 0.0) | (sub["turnover"] > 0.0)
        net = sub["net_pnl"].to_numpy(dtype=np.float64)
        rows.append(
            {
                "variant": variant_name,
                "regime": r_name,
                "n_bars": n_b,
                "bar_share": float(n_b / total_bars),
                "active_ratio": float(active.mean()),
                "gross_pnl_bps": float(sub["gross_pnl"].sum() * 1e4),
                "funding_pnl_bps": float(sub["funding_pnl"].sum() * 1e4),
                "costs_bps": float(sub["costs"].sum() * 1e4),
                "net_pnl_bps": float(sub["net_pnl"].sum() * 1e4),
                "max_drawdown_bps": float(max_drawdown_from_returns(net) * 1e4),
                "worst_bar_bps": float(np.min(net) * 1e4),
                "turnover": float(sub["turnover"].sum()),
            }
        )
    return pd.DataFrame(rows)


def _bootstrap_block_bars(n_bars: int, bar_minutes: float, cfg: StrategyConfig) -> int:
    """Mean bootstrap block: the longest planned holding period, or a tenth of a short sample.

    Shorter blocks cut open trades apart, so losses that later reverse no longer do so.
    """
    holding_bars = round((cfg.max_holding_hours * 60.0) / max(bar_minutes, 1e-6))
    return max(1, min(holding_bars, n_bars // 10))


# ---------------------------------------------------------------------------
# Clean Ablation Waterfall + Before-vs-After Comparison
# ---------------------------------------------------------------------------

def run_ablation_and_benchmarks(
    prices: pd.DataFrame,
    *,
    funding: pd.DataFrame | None = None,
    liquidity: pd.DataFrame | None = None,
    decomp_cfg: DecompositionConfig | None = None,
    regime_cfg: RegimeConfig | None = None,
    strategy_cfg: StrategyConfig | None = None,
    backtest_cfg: BacktestConfig | None = None,
    bar_freq: str | None = None,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Before-vs-After benchmarks and clean sequential ablation waterfall.

    Every Track A variant uses the exact same tradeable 2-leg USD-numeraire
    backtester, cost model, funding cashflows, and execution delay.
    """
    decomp_cfg = decomp_cfg or DecompositionConfig()
    regime_cfg = regime_cfg or RegimeConfig()
    strategy_cfg = strategy_cfg or StrategyConfig()
    backtest_cfg = backtest_cfg or BacktestConfig()

    idx = prices.index
    bar_minutes = infer_bar_minutes(idx, bar_freq=bar_freq)
    freq_str = bar_freq or f"{round(bar_minutes)}min"
    ppy = periods_per_year_from_freq(freq_str)

    decomp = decompose_premium(prices, cfg=decomp_cfg, bar_freq=freq_str)
    regimes = build_regime_frame(decomp, cfg=regime_cfg, bar_freq=freq_str)

    # Track A unified cost & funding
    bt_2leg = replace(backtest_cfg, track="2leg_direct")
    c1_2leg = compute_portfolio_one_way_cost_bps(prices, bt_2leg, liquidity=liquidity)
    _, f_diff_2leg = compute_funding_differential(idx, funding, bt_2leg)

    variants: dict[str, tuple[pd.DataFrame, BacktestConfig, pd.Series]] = {}

    # 00: Legacy v1 strategy logic under honest 2-leg tradeable accounting
    sig_legacy = build_legacy_v1_signals(decomp, bar_freq=freq_str)
    variants["00_legacy_v1_honest"] = (sig_legacy, bt_2leg, c1_2leg)

    # 01: Naive fixed-threshold mean reversion on p_raw (no gating)
    sig_naive = build_naive_signals(
        decomp["p_raw"],
        entry_bps=bt_2leg.naive_entry_bps,
        exit_bps=bt_2leg.naive_exit_bps,
        depeg_flag=None,
    )
    variants["01_naive_2leg"] = (sig_naive, bt_2leg, c1_2leg)

    # 02: + Layer 1 Zero-lag cross-asset FX depeg gate
    sig_depeg = build_naive_signals(
        decomp["p_raw"],
        entry_bps=bt_2leg.naive_entry_bps,
        exit_bps=bt_2leg.naive_exit_bps,
        depeg_flag=regimes["depeg_flag"],
    )
    variants["02_plus_depeg_gate"] = (sig_depeg, bt_2leg, c1_2leg)

    # 03: + Causal Kalman FX/idiosyncratic basis decomposition (simple threshold on denoised spread)
    kalman_total = (decomp["fx_hat"] + decomp["basis_smooth"]).rename("kalman_total")
    sig_kalman = build_naive_signals(
        kalman_total,
        entry_bps=bt_2leg.naive_entry_bps,
        exit_bps=bt_2leg.naive_exit_bps,
        depeg_flag=regimes["depeg_flag"],
    )
    variants["03_plus_kalman_basis"] = (sig_kalman, bt_2leg, c1_2leg)

    # 04: + Causal OU reversion + funding carry + Garleanu-Pedersen hysteresis deadband (no L2 stress gate)
    cfg_no_stress = replace(
        strategy_cfg,
        use_depeg_gate=True,
        use_regime_gate=False,
        use_self_exciting_gate=False,
    )
    sig_deadband = build_strategy_signals(
        decomp,
        regimes,
        one_way_cost_bps=c1_2leg,
        funding_diff_8h=f_diff_2leg if bt_2leg.include_funding else None,
        bar_freq=freq_str,
        cfg=cfg_no_stress,
    )
    variants["04_plus_cost_carry_deadband"] = (sig_deadband, bt_2leg, c1_2leg)

    # 05: + Layer 2 Vol-ratio + CUSUM + 2-state Markov stress gating (= upgraded_v2)
    cfg_v2 = replace(
        strategy_cfg,
        use_depeg_gate=True,
        use_regime_gate=True,
        use_self_exciting_gate=False,
    )
    sig_v2 = build_strategy_signals(
        decomp,
        regimes,
        one_way_cost_bps=c1_2leg,
        funding_diff_8h=f_diff_2leg if bt_2leg.include_funding else None,
        bar_freq=freq_str,
        cfg=cfg_v2,
    )
    variants["05_upgraded_v2"] = (sig_v2, bt_2leg, c1_2leg)

    # 06: + Layer 3 Discrete INGARCH(1,1) & fixed bar-unit Hawkes self-excitation gate
    cfg_se = replace(
        strategy_cfg,
        use_depeg_gate=True,
        use_regime_gate=True,
        use_self_exciting_gate=True,
    )
    sig_se = build_strategy_signals(
        decomp,
        regimes,
        one_way_cost_bps=c1_2leg,
        funding_diff_8h=f_diff_2leg if bt_2leg.include_funding else None,
        bar_freq=freq_str,
        cfg=cfg_se,
    )
    variants["06_plus_ingarch_hawkes"] = (sig_se, bt_2leg, c1_2leg)

    # 07: Track B Fully-costed 4-leg linear FX-hedged RV (BTC - ETH spread)
    ha = f"{bt_2leg.hedge_asset.upper()}{bt_2leg.quote_a.upper()}_close"
    hb = f"{bt_2leg.hedge_asset.upper()}{bt_2leg.quote_b.upper()}_close"
    if ha in prices.columns and hb in prices.columns:
        bt_4leg = replace(backtest_cfg, track="4leg_hedged_rv")
        c1_4leg = compute_portfolio_one_way_cost_bps(prices, bt_4leg, liquidity=liquidity)
        _, f_diff_4leg = compute_funding_differential(idx, funding, bt_4leg)
        # Signal for 4-leg RV: Kalman-denoised BTC basis minus w * ETH basis (FX factor cancels!)
        eth_spread = np.log(prices[ha].clip(lower=1e-12)) - np.log(prices[hb].clip(lower=1e-12))
        rv_raw = (decomp["p_raw"] - float(bt_4leg.hedge_weight) * eth_spread).rename("rv_raw")
        rv_hl = max(2.0, 30.0 / max(bar_minutes, 1.0))
        rv_smooth = rv_raw.ewm(halflife=rv_hl, adjust=False, min_periods=1).mean().rename("rv_smooth")
        sig_4leg = build_strategy_signals(
            decomp,
            regimes,
            one_way_cost_bps=c1_4leg,
            funding_diff_8h=f_diff_4leg if bt_4leg.include_funding else None,
            bar_freq=freq_str,
            cfg=cfg_v2,
            signal_series=rv_smooth,
        )
        variants["07_hedged_4leg_rv"] = (sig_4leg, bt_4leg, c1_4leg)

    # Execute backtests across all variants
    metric_rows: list[dict[str, Any]] = []
    logs: dict[str, pd.DataFrame] = {}
    trades: dict[str, pd.DataFrame] = {}
    attribution_frames: list[pd.DataFrame] = []

    for name, (sig_df, bt_cfg, c1_ser) in variants.items():
        tlog, tdf, met = run_tradeable_backtest(
            prices,
            sig_df["target_position"],
            usdc_usdt_rate=decomp["usdc_usdt_rate"],
            cfg=bt_cfg,
            funding=funding,
            liquidity=liquidity,
            one_way_cost_bps=c1_ser,
            action=sig_df.get("action"),
            bar_freq=freq_str,
        )
        logs[name] = tlog
        trades[name] = tdf
        metric_rows.append({"variant": name, **met})
        if name in {"00_legacy_v1_honest", "01_naive_2leg", "05_upgraded_v2", "07_hedged_4leg_rv"}:
            attribution_frames.append(compute_regime_attribution(tlog, regimes["regime"], variant_name=name))

    metrics_df = pd.DataFrame(metric_rows)
    attribution_df = pd.concat(attribution_frames, ignore_index=True) if attribution_frames else pd.DataFrame()

    # Paired Politis-Romano stationary block-bootstrap 95% CIs
    references = ("01_naive_2leg", "00_legacy_v1_honest", "04_plus_cost_carry_deadband")
    deltas = stationary_block_bootstrap_deltas(
        logs["05_upgraded_v2"]["net_pnl"],
        {name: logs[name]["net_pnl"] for name in references},
        periods_per_year=ppy,
        n_boot=n_boot,
        avg_block_len=_bootstrap_block_bars(len(idx), bar_minutes, strategy_cfg),
        seed=seed,
    )
    boot_rows = [{"comparison": f"05_upgraded_v2_vs_{name}", **delta} for name, delta in deltas.items()]
    bootstrap_df = pd.DataFrame(boot_rows)

    # Self-excitation convergence diagnostics (proving Hawkes + INGARCH actually work cleanly!)
    se_diag = {
        "shock_event_count": int(regimes["shock_event"].sum()),
        "shock_event_rate": float(regimes["shock_event"].mean()),
        "hawkes_fit_ok_ratio": float(regimes["hawkes_fit_ok"].mean()),
        "hawkes_n_mean": float(regimes["hawkes_n"].dropna().mean()) if regimes["hawkes_n"].notna().any() else float("nan"),
        "hawkes_n_max": float(regimes["hawkes_n"].dropna().max()) if regimes["hawkes_n"].notna().any() else float("nan"),
        "ingarch_fit_ok_ratio": float(regimes["ingarch_fit_ok"].mean()),
        "ingarch_n_mean": float(regimes["ingarch_n"].dropna().mean()) if regimes["ingarch_n"].notna().any() else float("nan"),
        "ingarch_n_max": float(regimes["ingarch_n"].dropna().max()) if regimes["ingarch_n"].notna().any() else float("nan"),
        "depeg_bar_count": int(regimes["depeg_flag"].sum()),
        "stress_bar_count": int(regimes["stress_flag"].sum()),
    }

    return {
        "decomp": decomp,
        "regimes": regimes,
        "signals_v2": sig_v2,
        "metrics": metrics_df,
        "logs": logs,
        "trades": trades,
        "attribution": attribution_df,
        "bootstrap": bootstrap_df,
        "self_excitation_diagnostics": se_diag,
    }


# ---------------------------------------------------------------------------
# Purged & Embargoed Expanding-Window Monthly Walk-Forward OOS
# ---------------------------------------------------------------------------

def _build_monthly_walkforward_folds(
    index: pd.DatetimeIndex,
    *,
    min_train_months: int = 3,
    embargo_hours: float = 24.0,
) -> list[dict[str, Any]]:
    """Construct expanding monthly folds with a strict purge/embargo gap before each OOS test month."""
    if index.empty:
        return []
    months = sorted(index.tz_localize(None).to_period("M").unique())
    min_tr = max(1, int(min_train_months))
    if len(months) <= min_tr:
        return []

    embargo_td = pd.Timedelta(hours=max(0.0, float(embargo_hours)))
    folds: list[dict[str, Any]] = []
    for k in range(min_tr, len(months)):
        test_period = months[k]
        test_start = pd.Timestamp(test_period.start_time, tz="UTC")
        test_end = pd.Timestamp(test_period.end_time, tz="UTC")
        train_start = index[0]
        train_end_purged = test_start - embargo_td

        # Verify sufficient rows in train and test
        tr_count = int(((index >= train_start) & (index <= train_end_purged)).sum())
        te_count = int(((index >= test_start) & (index <= test_end)).sum())
        if tr_count < 100 or te_count < 50:
            continue
        folds.append(
            {
                "fold_id": len(folds) + 1,
                "test_month": str(test_period),
                "train_start": train_start,
                "train_end_purged": train_end_purged,
                "test_start": test_start,
                "test_end": test_end,
                "train_bars": tr_count,
                "test_bars": te_count,
            }
        )
    return folds


def run_purged_walkforward(
    prices: pd.DataFrame,
    *,
    funding: pd.DataFrame | None = None,
    liquidity: pd.DataFrame | None = None,
    decomp_cfg: DecompositionConfig | None = None,
    regime_cfg: RegimeConfig | None = None,
    strategy_cfg: StrategyConfig | None = None,
    backtest_cfg: BacktestConfig | None = None,
    grid_spec: dict[str, list[float]] | None = None,
    min_train_months: int = 3,
    embargo_hours: float = 24.0,
    min_train_trades: int = 15,
    bar_freq: str | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Expanding-window monthly walk-forward with purge/embargo and STRICT train-only selection.

    - Zero OOS leakage: parameter selection sees ONLY [train_start, train_end_purged].
    - Identical code path on train and test (build_strategy_signals + run_tradeable_backtest).
    - Computes Deflated Sharpe Ratio (DSR) adjusting for exact trial count M = len(grid).
    """
    decomp_cfg = decomp_cfg or DecompositionConfig()
    regime_cfg = regime_cfg or RegimeConfig()
    strategy_cfg = strategy_cfg or StrategyConfig()
    backtest_cfg = backtest_cfg or BacktestConfig()
    bt_cfg = replace(backtest_cfg, track="2leg_direct")

    idx = prices.index
    bar_minutes = infer_bar_minutes(idx, bar_freq=bar_freq)
    freq_str = bar_freq or f"{round(bar_minutes)}min"
    ppy = periods_per_year_from_freq(freq_str)

    folds = _build_monthly_walkforward_folds(
        idx,
        min_train_months=min_train_months,
        embargo_hours=embargo_hours,
    )
    if not folds:
        return {
            "fold_metrics": pd.DataFrame(),
            "stitched_summary": pd.DataFrame(),
            "stitched_returns": pd.DataFrame(),
            "bootstrap": pd.DataFrame(),
        }

    # Build hyperparameter grid (compact, economically interpretable).
    # A parameter that the given grid leaves out keeps its configured value.
    configured = {
        "entry_cost_multiplier": strategy_cfg.entry_cost_multiplier,
        "carry_weight": strategy_cfg.carry_weight,
        "rebalance_deadband": strategy_cfg.rebalance_deadband,
        "markov_enter_prob": regime_cfg.markov_enter_prob,
    }
    default_grid = {
        "entry_cost_multiplier": [1.0, 1.5, 2.0],
        "carry_weight": [0.0, 0.5, 1.0],
        "rebalance_deadband": [0.15, 0.30],
        "markov_enter_prob": [0.75, 0.90],
    }
    gs = grid_spec or default_grid
    unknown = sorted(set(gs) - set(configured))
    if unknown:
        raise ValueError(f"Unknown walk-forward grid parameters: {unknown}. Expected a subset of {sorted(configured)}.")
    entry_mults, carry_ws, deadbands, markov_ps = (
        [float(x) for x in gs.get(name, [value])] for name, value in configured.items()
    )

    combos = [
        {
            "entry_cost_multiplier": em,
            "carry_weight": cw,
            "rebalance_deadband": db,
            "markov_enter_prob": mp,
        }
        for em, cw, db, mp in product(entry_mults, carry_ws, deadbands, markov_ps)
    ]
    n_trials = len(combos)

    # Align settlements to the bars once, because every backtest below looks them up again
    if funding is not None and not funding.empty:
        funding = funding.reindex(idx)

    # Precompute strictly causal (prefix-invariant!) decomposition, costs, funding,
    # and regime frames for each distinct markov_enter_prob value.
    # Because every step is strictly causal, slicing [:train_end_purged] is mathematically
    # bit-for-bit identical to recomputing on prices.loc[:train_end_purged].
    decomp_full = decompose_premium(prices, cfg=decomp_cfg, bar_freq=freq_str)
    c1_full = compute_portfolio_one_way_cost_bps(prices, bt_cfg, liquidity=liquidity)
    _, f_diff_full = compute_funding_differential(idx, funding, bt_cfg)

    regimes_by_mp: dict[float, pd.DataFrame] = {}
    for mp in sorted(set(markov_ps)):
        rc = replace(regime_cfg, markov_enter_prob=mp, enable_ingarch=False, enable_hawkes=False)
        regimes_by_mp[mp] = build_regime_frame(decomp_full, cfg=rc, bar_freq=freq_str)

    # Benchmark signals on the exact same full causal timeline
    sig_naive_full = build_naive_signals(
        decomp_full["p_raw"],
        entry_bps=bt_cfg.naive_entry_bps,
        exit_bps=bt_cfg.naive_exit_bps,
        depeg_flag=None,
    )

    sig_legacy_full = build_legacy_v1_signals(decomp_full, bar_freq=freq_str)

    # OU dynamics do not depend on the grid
    signal_minutes = infer_bar_minutes(idx, bar_freq=freq_str)
    ou_basis = estimate_causal_ou_params(decomp_full["basis_smooth"], bar_minutes=signal_minutes, cfg=strategy_cfg)
    ou_fx = estimate_causal_ou_params(decomp_full["fx_hat"], bar_minutes=signal_minutes, cfg=strategy_cfg)

    # Precompute full causal trade logs for each combo ONCE (strictly causal prefix-invariant!),
    # then select best combo on each fold STRICTLY using metrics over [train_start, train_end_purged]!
    combo_logs: list[pd.DataFrame] = []
    for combo in combos:
        sc = replace(
            strategy_cfg,
            entry_cost_multiplier=combo["entry_cost_multiplier"],
            carry_weight=combo["carry_weight"],
            rebalance_deadband=combo["rebalance_deadband"],
            use_depeg_gate=True,
            use_regime_gate=True,
            use_self_exciting_gate=False,
        )
        reg_df = regimes_by_mp[combo["markov_enter_prob"]]
        sig_df = build_strategy_signals(
            decomp_full,
            reg_df,
            one_way_cost_bps=c1_full,
            funding_diff_8h=f_diff_full if bt_cfg.include_funding else None,
            bar_freq=freq_str,
            cfg=sc,
            ou_basis=ou_basis,
            ou_fx=ou_fx,
        )
        tlog = build_trade_log(
            prices,
            sig_df["target_position"],
            usdc_usdt_rate=decomp_full["usdc_usdt_rate"],
            cfg=bt_cfg,
            funding=funding,
            liquidity=liquidity,
            one_way_cost_bps=c1_full,
            bar_freq=freq_str,
        )
        combo_logs.append(tlog[["pos_sig", "pos_exec", "net_pnl"]])

    fold_rows: list[dict[str, Any]] = []
    selections: list[tuple[dict[str, float], float, int]] = []
    v2_target = pd.Series(0.0, index=idx)
    oos_mask = np.zeros(len(idx), dtype=bool)

    for fold in folds:
        tr_mask = (idx >= fold["train_start"]) & (idx <= fold["train_end_purged"])
        te_mask = (idx >= fold["test_start"]) & (idx <= fold["test_end"])

        # STRICTLY TRAIN-ONLY PARAMETER SELECTION
        best_idx = 0
        best_obj = -1e18
        best_train_sr = 0.0
        best_train_trades = 0
        fold_train_srs_bar: list[float] = []

        for c_i, tlog in enumerate(combo_logs):
            tr_ret = tlog["net_pnl"].to_numpy(dtype=np.float64)[tr_mask]
            tr_std = float(np.std(tr_ret, ddof=1)) if tr_ret.size > 1 else 0.0
            tr_sr_bar = float(np.mean(tr_ret) / tr_std) if tr_std > 1e-15 else 0.0
            tr_sr_ann = tr_sr_bar * math.sqrt(ppy)
            fold_train_srs_bar.append(tr_sr_bar)

            # Count position entries in train window
            pos_tr = tlog["pos_exec"].to_numpy(dtype=np.float64)[tr_mask]
            prev_tr = np.concatenate([[0.0], pos_tr[:-1]])
            n_entries = int(np.sum((prev_tr == 0.0) & (pos_tr != 0.0)) + np.sum((prev_tr * pos_tr) < 0.0))

            # Pure train-only risk-adjusted objective with minimum activity guard
            obj = tr_sr_ann
            if n_entries < int(min_train_trades):
                obj -= 100.0
            if obj > best_obj:
                best_obj = obj
                best_idx = c_i
                best_train_sr = tr_sr_ann
                best_train_trades = n_entries

        selections.append((combos[best_idx], best_train_sr, best_train_trades))
        v2_target.loc[te_mask] = combo_logs[best_idx]["pos_sig"].loc[te_mask]
        oos_mask |= te_mask

    # Run each strategy as one account that starts flat at the first test bar. It pays to enter
    # any position inherited from the training period and to trade between selected rules.
    def _oos_account(target: pd.Series) -> pd.DataFrame:
        return build_trade_log(
            prices,
            target.where(oos_mask, 0.0),
            usdc_usdt_rate=decomp_full["usdc_usdt_rate"],
            cfg=bt_cfg,
            funding=funding,
            liquidity=liquidity,
            one_way_cost_bps=c1_full,
            bar_freq=freq_str,
        )

    log_v2 = _oos_account(v2_target)
    log_naive = _oos_account(sig_naive_full["target_position"])
    log_legacy = _oos_account(sig_legacy_full["target_position"])

    for fold, (chosen, best_train_sr, best_train_trades) in zip(folds, selections, strict=True):
        te_mask = (idx >= fold["test_start"]) & (idx <= fold["test_end"])
        te_v2 = log_v2.loc[te_mask]
        te_naive = log_naive.loc[te_mask]
        te_legacy = log_legacy.loc[te_mask]

        lo_v2 = lo_sharpe_inference(te_v2["net_pnl"], periods_per_year=ppy)
        lo_nv = lo_sharpe_inference(te_naive["net_pnl"], periods_per_year=ppy)
        lo_lg = lo_sharpe_inference(te_legacy["net_pnl"], periods_per_year=ppy)

        fold_rows.append(
            {
                "fold_id": fold["fold_id"],
                "test_month": fold["test_month"],
                "train_bars": fold["train_bars"],
                "test_bars": fold["test_bars"],
                "selected_entry_cost_mult": chosen["entry_cost_multiplier"],
                "selected_carry_weight": chosen["carry_weight"],
                "selected_deadband": chosen["rebalance_deadband"],
                "selected_markov_prob": chosen["markov_enter_prob"],
                "train_sharpe_ann": float(best_train_sr),
                "train_entries": int(best_train_trades),
                "oos_v2_sharpe_ann": lo_v2["sharpe_ann"],
                "oos_v2_return_bps": float((np.prod(1.0 + te_v2["net_pnl"].to_numpy()) - 1.0) * 1e4),
                "oos_v2_max_dd_bps": float(max_drawdown_from_returns(te_v2["net_pnl"].to_numpy()) * 1e4),
                "oos_v2_turnover": float(te_v2["turnover"].sum()),
                "oos_naive_sharpe_ann": lo_nv["sharpe_ann"],
                "oos_naive_return_bps": float((np.prod(1.0 + te_naive["net_pnl"].to_numpy()) - 1.0) * 1e4),
                "oos_naive_max_dd_bps": float(max_drawdown_from_returns(te_naive["net_pnl"].to_numpy()) * 1e4),
                "oos_legacy_sharpe_ann": lo_lg["sharpe_ann"],
                "oos_legacy_return_bps": float((np.prod(1.0 + te_legacy["net_pnl"].to_numpy()) - 1.0) * 1e4),
                "oos_legacy_max_dd_bps": float(max_drawdown_from_returns(te_legacy["net_pnl"].to_numpy()) * 1e4),
            }
        )

    fold_df = pd.DataFrame(fold_rows)

    # Stitch continuous strictly-OOS return streams
    stitched_v2 = log_v2.loc[oos_mask, "net_pnl"]
    stitched_naive = log_naive.loc[oos_mask, "net_pnl"]
    stitched_legacy = log_legacy.loc[oos_mask, "net_pnl"]
    stitched_turn_v2 = log_v2.loc[oos_mask, "turnover"]

    stitched_returns = pd.DataFrame(
        {
            "upgraded_v2_wf_oos": stitched_v2,
            "naive_2leg_oos": stitched_naive,
            "legacy_v1_honest_oos": stitched_legacy,
        }
    )

    # Same rule and risk per unit of position, held at v2's average size
    v2_size = float(log_v2.loc[oos_mask, "pos_held"].abs().mean())
    naive_size = float(log_naive.loc[oos_mask, "pos_held"].abs().mean())
    stitched_matched = stitched_naive * (v2_size / naive_size if naive_size > 0.0 else 0.0)

    # Dispersion across trials on the last, longest training window
    trial_sr_std = float(np.std(fold_train_srs_bar, ddof=1)) if len(fold_train_srs_bar) > 1 else None

    summary_rows: list[dict[str, Any]] = []
    for label, ser, trials in (
        ("upgraded_v2_wf_oos", stitched_v2, n_trials),
        ("naive_2leg_oos", stitched_naive, 1),
        ("naive_2leg_same_exposure_oos", stitched_matched, 1),
        ("legacy_v1_honest_oos", stitched_legacy, 1),
    ):
        lo = lo_sharpe_inference(ser, periods_per_year=ppy)
        psr = probabilistic_sharpe_ratio(ser, inference=lo)
        dsr = deflated_sharpe_ratio(
            ser, n_trials=trials, trial_sr_std_bar=trial_sr_std if trials > 1 else None, inference=lo
        )
        arr = ser.to_numpy(dtype=np.float64)
        cum_ret = float(np.prod(1.0 + np.clip(arr, -0.999999, None)) - 1.0)
        mdd = max_drawdown_from_returns(arr)
        summary_rows.append(
            {
                "strategy": label,
                "n_oos_bars": int(arr.size),
                "n_folds": len(folds),
                "cum_return_bps": cum_ret * 1e4,
                "max_drawdown_bps": mdd * 1e4,
                "sharpe_ann": lo["sharpe_ann"],
                "se_sharpe_ann": lo["se_sharpe_ann"],
                "t_stat_lo": lo["t_stat_lo"],
                "p_value_lo": lo["p_value_lo"],
                "lrv_ratio": lo["lrv_ratio"],
                "psr": psr,
                "dsr": dsr["dsr"],
                "n_trials_adjusted": int(trials),
                "total_turnover": float(stitched_turn_v2.sum()) if label == "upgraded_v2_wf_oos" else float("nan"),
            }
        )
    stitched_summary = pd.DataFrame(summary_rows)

    deltas = stationary_block_bootstrap_deltas(
        stitched_v2,
        {
            "wf_oos_v2_vs_naive": stitched_naive,
            "wf_oos_v2_vs_naive_same_exposure": stitched_matched,
            "wf_oos_v2_vs_legacy_v1": stitched_legacy,
        },
        periods_per_year=ppy,
        n_boot=n_boot,
        avg_block_len=_bootstrap_block_bars(len(stitched_v2), bar_minutes, strategy_cfg),
        seed=seed,
    )
    boot_rows = [{"comparison": name, **delta} for name, delta in deltas.items()]

    return {
        "fold_metrics": fold_df,
        "stitched_summary": stitched_summary,
        "stitched_returns": stitched_returns,
        "bootstrap": pd.DataFrame(boot_rows),
        "n_trials": n_trials,
    }


# ---------------------------------------------------------------------------
# Fee & Latency Capacity Surface
# ---------------------------------------------------------------------------

def run_fee_latency_sensitivity(
    prices: pd.DataFrame,
    *,
    funding: pd.DataFrame | None = None,
    liquidity: pd.DataFrame | None = None,
    decomp_cfg: DecompositionConfig | None = None,
    regime_cfg: RegimeConfig | None = None,
    strategy_cfg: StrategyConfig | None = None,
    backtest_cfg: BacktestConfig | None = None,
    fee_grid_bps: list[float] | None = None,
    latency_grid_bars: list[int] | None = None,
    bar_freq: str | None = None,
) -> pd.DataFrame:
    """Evaluate fee (capacity) and execution-latency decay across upgraded_v2, naive, and legacy_v1."""
    decomp_cfg = decomp_cfg or DecompositionConfig()
    regime_cfg = regime_cfg or RegimeConfig()
    strategy_cfg = strategy_cfg or StrategyConfig()
    backtest_cfg = backtest_cfg or BacktestConfig()

    fees = fee_grid_bps or [0.0, 0.5, 1.0, 2.0, 4.0]
    delays = latency_grid_bars or [0, 1, 2, 5]

    idx = prices.index
    bar_minutes = infer_bar_minutes(idx, bar_freq=bar_freq)
    freq_str = bar_freq or f"{round(bar_minutes)}min"

    # Align settlements to the bars once, because every backtest below looks them up again
    if funding is not None and not funding.empty:
        funding = funding.reindex(idx)

    decomp = decompose_premium(prices, cfg=decomp_cfg, bar_freq=freq_str)
    reg_fast = replace(regime_cfg, enable_ingarch=False, enable_hawkes=False)
    regimes = build_regime_frame(decomp, cfg=reg_fast, bar_freq=freq_str)

    bt_base = replace(backtest_cfg, track="2leg_direct")
    _, f_diff = compute_funding_differential(idx, funding, bt_base)

    # Precompute naive and legacy_v1 signals (fee-invariant)
    sig_naive = build_naive_signals(
        decomp["p_raw"],
        entry_bps=bt_base.naive_entry_bps,
        exit_bps=bt_base.naive_exit_bps,
        depeg_flag=None,
    )
    sig_legacy = build_legacy_v1_signals(decomp, bar_freq=freq_str)

    # OU dynamics do not depend on the fee
    signal_minutes = infer_bar_minutes(idx, bar_freq=freq_str)
    ou_basis = estimate_causal_ou_params(decomp["basis_smooth"], bar_minutes=signal_minutes, cfg=strategy_cfg)
    ou_fx = estimate_causal_ou_params(decomp["fx_hat"], bar_minutes=signal_minutes, cfg=strategy_cfg)

    rows: list[dict[str, Any]] = []
    # Full 2D fee x latency grid for upgraded_v2 (cost-aware: re-computes deadband for each fee tier!)
    # and 1D fee/latency slices for naive and legacy_v1 at base delay / base fee.
    for fee in fees:
        bt_f = replace(bt_base, fee_bps_per_leg=float(fee))
        c1_f = compute_portfolio_one_way_cost_bps(prices, bt_f, liquidity=liquidity)
        sig_v2_f = build_strategy_signals(
            decomp,
            regimes,
            one_way_cost_bps=c1_f,
            funding_diff_8h=f_diff if bt_f.include_funding else None,
            bar_freq=freq_str,
            cfg=replace(strategy_cfg, use_depeg_gate=True, use_regime_gate=True, use_self_exciting_gate=False),
            ou_basis=ou_basis,
            ou_fx=ou_fx,
        )

        for delay in delays:
            bt_fd = replace(bt_f, execution_delay_bars=int(delay))
            _, _, met_v2 = run_tradeable_backtest(
                prices,
                sig_v2_f["target_position"],
                usdc_usdt_rate=decomp["usdc_usdt_rate"],
                cfg=bt_fd,
                funding=funding,
                liquidity=liquidity,
                one_way_cost_bps=c1_f,
                action=sig_v2_f["action"],
                bar_freq=freq_str,
            )
            rows.append(
                {
                    "strategy": "upgraded_v2",
                    "fee_bps_per_leg": float(fee),
                    "execution_delay_bars": int(delay),
                    "delay_minutes": float(delay * bar_minutes),
                    **met_v2,
                }
            )

            # Evaluate benchmarks on the cross slices (base delay OR base fee)
            if int(delay) == int(bt_base.execution_delay_bars) or abs(float(fee) - float(bt_base.fee_bps_per_leg)) < 1e-9:
                for b_name, b_sig in (("naive_2leg", sig_naive), ("legacy_v1_honest", sig_legacy)):
                    _, _, met_b = run_tradeable_backtest(
                        prices,
                        b_sig["target_position"],
                        usdc_usdt_rate=decomp["usdc_usdt_rate"],
                        cfg=bt_fd,
                        funding=funding,
                        liquidity=liquidity,
                        one_way_cost_bps=c1_f,
                        action=b_sig["action"],
                        bar_freq=freq_str,
                    )
                    rows.append(
                        {
                            "strategy": b_name,
                            "fee_bps_per_leg": float(fee),
                            "execution_delay_bars": int(delay),
                            "delay_minutes": float(delay * bar_minutes),
                            **met_b,
                        }
                    )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Fixed Rules Across Pairs, Before and After the Development Period
# ---------------------------------------------------------------------------

def daily_returns(net_pnl: pd.Series) -> pd.Series:
    """Compound bar-close returns by UTC day. The bar closing at midnight belongs to the day before."""
    day = (net_pnl.index - pd.Timedelta(1, "ns")).floor("D")
    return (1.0 + net_pnl).groupby(day).prod() - 1.0


def _count_entries(pos_exec: pd.Series) -> int:
    """Number of times an account that starts flat opens a position or flips its side."""
    side = np.sign(pos_exec.to_numpy(dtype=np.float64))
    return int(np.sum((side != 0.0) & (side != np.concatenate([[0.0], side[:-1]]))))


def _rule_targets(
    decomp: pd.DataFrame,
    regimes: pd.DataFrame,
    *,
    one_way_cost_bps: pd.Series,
    funding_diff_8h: pd.Series | None,
    bar_freq: str,
    strategy_cfg: StrategyConfig,
    edge_cfg: CalibratedEdgeConfig,
    backtest_cfg: BacktestConfig,
) -> dict[str, pd.Series]:
    """Target positions of the baseline, v2 and the calibrated-edge rule on one pair."""
    naive = build_naive_signals(decomp["p_raw"], entry_bps=backtest_cfg.naive_entry_bps, exit_bps=backtest_cfg.naive_exit_bps)
    inputs: dict[str, Any] = {
        "one_way_cost_bps": one_way_cost_bps,
        "funding_diff_8h": funding_diff_8h,
        "bar_freq": bar_freq,
    }
    v2_cfg = replace(strategy_cfg, use_depeg_gate=True, use_regime_gate=True, use_self_exciting_gate=False)
    return {
        "naive_2leg": naive["target_position"],
        "upgraded_v2": build_strategy_signals(decomp, regimes, **inputs, cfg=v2_cfg)["target_position"],
        "calibrated_edge": build_calibrated_edge_signals(decomp, regimes, **inputs, cfg=edge_cfg)["target_position"],
    }


def run_cross_pair_comparison(
    prices: pd.DataFrame,
    *,
    windows: Mapping[str, tuple[pd.Timestamp, pd.Timestamp]],
    assets: Sequence[str],
    funding: pd.DataFrame | None = None,
    decomp_cfg: DecompositionConfig | None = None,
    regime_cfg: RegimeConfig | None = None,
    strategy_cfg: StrategyConfig | None = None,
    edge_cfg: CalibratedEdgeConfig | None = None,
    backtest_cfg: BacktestConfig | None = None,
    scenarios: Sequence[tuple[float, int]] | None = None,
    bar_freq: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Run fixed rules on every pair and as one equally weighted book, in each time window.

    A window (start, end] is a separate account that starts flat and pays to enter any position its
    rule already holds. Earlier bars only warm up the filters. ``scenarios`` lists the
    (fee_bps_per_leg, execution_delay_bars) pairs to run and defaults to the configured one.

    Returns ``summary``, one row per window, scenario, rule and pair, and ``returns``, the per-bar
    net returns under the first scenario.
    """
    decomp_cfg = decomp_cfg or DecompositionConfig()
    regime_cfg = replace(regime_cfg or RegimeConfig(), enable_ingarch=False, enable_hawkes=False)
    strategy_cfg = strategy_cfg or StrategyConfig()
    edge_cfg = edge_cfg or CalibratedEdgeConfig()
    backtest_cfg = replace(backtest_cfg or BacktestConfig(), track="2leg_direct")
    scenarios = scenarios or [(backtest_cfg.fee_bps_per_leg, backtest_cfg.execution_delay_bars)]

    idx = prices.index
    freq_str = bar_freq or f"{round(infer_bar_minutes(idx))}min"
    if funding is not None and not funding.empty:
        funding = funding.reindex(idx)

    logs: dict[tuple[str, float, int, str, str], pd.DataFrame] = {}
    for asset in assets:
        others = tuple(a for a in assets if a != asset)
        decomp = decompose_premium(prices, cfg=replace(decomp_cfg, target_asset=asset, proxy_assets=others), bar_freq=freq_str)
        regimes = build_regime_frame(decomp, cfg=regime_cfg, bar_freq=freq_str)
        for fee, delay in scenarios:
            bt = replace(backtest_cfg, target_asset=asset, fee_bps_per_leg=float(fee), execution_delay_bars=int(delay))
            cost = compute_portfolio_one_way_cost_bps(prices, bt)
            _, funding_diff = compute_funding_differential(idx, funding, bt)
            targets = _rule_targets(
                decomp,
                regimes,
                one_way_cost_bps=cost,
                funding_diff_8h=funding_diff if bt.include_funding else None,
                bar_freq=freq_str,
                strategy_cfg=strategy_cfg,
                edge_cfg=edge_cfg,
                backtest_cfg=bt,
            )
            for window, (start, end) in windows.items():
                inside = (idx > start) & (idx <= end)
                for rule, target in targets.items():
                    log = build_trade_log(
                        prices,
                        target.where(inside, 0.0),
                        usdc_usdt_rate=decomp["usdc_usdt_rate"],
                        cfg=bt,
                        funding=funding,
                        one_way_cost_bps=cost,
                        bar_freq=freq_str,
                    )
                    logs[window, fee, delay, rule, asset] = log.loc[inside]

    flows = ["net_pnl", "gross_pnl", "funding_pnl", "costs", "turnover"]
    holdings = {asset: [asset] for asset in assets} | {"book": list(assets)}
    rows: list[dict[str, Any]] = []
    returns: dict[str, pd.Series] = {}
    for window, (fee, delay), rule in product(windows, scenarios, ("naive_2leg", "upgraded_v2", "calibrated_edge")):
        for name, held in holdings.items():
            accounts = [logs[window, fee, delay, rule, asset] for asset in held]
            account = pd.DataFrame(np.mean([log[flows].to_numpy() for log in accounts], axis=0), index=accounts[0].index, columns=flows)
            net = account["net_pnl"]
            inference = lo_sharpe_inference(daily_returns(net), periods_per_year=365.25, max_lag=10)
            rows.append(
                {
                    "window": window,
                    "fee_bps_per_leg": float(fee),
                    "execution_delay_bars": int(delay),
                    "rule": rule,
                    "pair": name,
                    "net_return_bps": float((np.prod(1.0 + net.to_numpy()) - 1.0) * 1e4),
                    "max_drawdown_bps": max_drawdown_from_returns(net.to_numpy()) * 1e4,
                    "sharpe_ann": inference["sharpe_ann"],
                    "se_sharpe_ann": inference["se_sharpe_ann"],
                    "t_stat_lo": inference["t_stat_lo"],
                    "gross_pnl_bps": float(account["gross_pnl"].sum() * 1e4),
                    "funding_pnl_bps": float(account["funding_pnl"].sum() * 1e4),
                    "costs_bps": float(account["costs"].sum() * 1e4),
                    "turnover": float(account["turnover"].sum()),
                    "n_entries": sum(_count_entries(log["pos_exec"]) for log in accounts),
                    "active_ratio": float(np.mean([(log["pos_held"] != 0.0).mean() for log in accounts])),
                }
            )
            if (fee, delay) == tuple(scenarios[0]):
                returns[f"{window}/{rule}/{name}"] = net
    return {"summary": pd.DataFrame(rows), "returns": pd.DataFrame(returns)}


def bootstrap_daily_net_return(
    returns: pd.Series,
    benchmark: pd.Series | None = None,
    *,
    block_days: int,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Stationary-bootstrap 95% interval for the total net return in bps, against a benchmark or cash."""
    daily = daily_returns(returns)
    other = daily_returns(benchmark) if benchmark is not None else pd.Series(0.0, index=daily.index)
    delta = stationary_block_bootstrap_deltas(
        daily, {"b": other}, periods_per_year=365.25, n_boot=n_boot, avg_block_len=block_days, seed=seed
    )["b"]
    return {
        "delta_net_bps": delta["delta_cum_return"] * 1e4,
        "ci_low_bps": delta["delta_cum_return_ci_low"] * 1e4,
        "ci_high_bps": delta["delta_cum_return_ci_high"] * 1e4,
    }
