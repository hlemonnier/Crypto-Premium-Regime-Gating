"""Institutional-grade tradeable backtester for USDC/USDT crypto spreads.

Guarantees apples-to-apples, 100% tradeable PnL accounting across ALL variants:
- Track A (`2leg_direct`): Direct pair trade (short BTCUSDC, long BTCUSDT for q > 0)
  with exact USD/USDT-numeraire mark-to-market translation:
      r_pair(t) = -r_USDC(t) * (E_t / E_{t-1}) + r_USDT(t)
  where E_t is the causal USDC/USDT exchange rate. During a USDC depeg, this
  captures exact USD-denominated exposure (no free/untradeable FX hedge!).
- Track B (`4leg_hedged_rv`): Fully-costed linear 4-leg RV portfolio
  (BTCUSDC - BTCUSDT) - w * (ETHUSDC - ETHUSDT), paying fees, half-spread,
  impact, and funding on ALL 4 legs.
- Exact 8-hour funding-rate settlement cashflows when funding data is provided.
- Strict execution latency modeling (`execution_delay_bars`: 0, 1, 2, 5 bars).
- Unified cost accounting (zero 2x mismatch between strategy and backtest).
- Fixed active-bar metrics including 100% of entry-bar costs, mathematically
  exact active annualization sqrt(active_ratio * periods_per_year), exact
  completed-trade holding duration, compounded equity & drawdown, and Lo (2002)
  autocorrelation-adjusted Sharpe inference.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.decomposition import infer_bar_minutes
from src.execution_model import (
    ExecutionCostConfig,
    compute_four_leg_cost_series,
    compute_pair_cost_frame,
    spot_borrow_cost_per_bar_bps,
)
from src.stats import (
    deflated_sharpe_ratio,
    expected_shortfall,
    lo_sharpe_inference,
    periods_per_year_from_freq,
    probabilistic_sharpe_ratio,
)

VALID_TRACKS = {"2leg_direct", "4leg_hedged_rv"}


@dataclass(frozen=True)
class BacktestConfig:
    track: str = "2leg_direct"
    target_asset: str = "BTC"
    hedge_asset: str = "ETH"
    hedge_weight: float = 1.0
    quote_a: str = "USDC"
    quote_b: str = "USDT"
    execution_delay_bars: int = 1
    fee_bps_per_leg: float = 1.0
    half_spread_bps_per_leg: float = 0.15
    impact_coeff: float = 0.25
    order_notional_usd: float = 100_000.0
    spot_short_borrow_apr: float = 0.0
    usdc_collateral_weight: float = 0.0
    include_funding: bool = True
    naive_entry_bps: float = 10.0
    naive_exit_bps: float = 0.0


def _leg_close(prices: pd.DataFrame, asset: str, quote: str) -> pd.Series:
    for col in (f"{asset.upper()}{quote.upper()}_close", f"{asset.upper()}{quote.upper()}"):
        if col in prices.columns:
            return pd.to_numeric(prices[col], errors="coerce").astype(np.float64)
    raise KeyError(f"Missing price column for {asset.upper()}{quote.upper()}_close")


def _traded_bars(prices: pd.DataFrame, asset: str, quote: str) -> pd.Series:
    """True where the leg has a price from a trade in that bar, so an order can fill there.

    Ingestion forward-fills short gaps with zero volume. That close is a carried price, not a
    market. A leg with no positive volume anywhere has no volume data, so its price decides.
    """
    traded = _leg_close(prices, asset, quote).notna()
    symbol = f"{asset.upper()}{quote.upper()}"
    for col in (f"{symbol}_volume", f"{symbol}_quote_volume"):
        if col in prices.columns:
            has_volume = pd.to_numeric(prices[col], errors="coerce").gt(0.0)
            return traded & has_volume if bool(has_volume.any()) else traded
    return traded


def _to_execution_cost_config(cfg: BacktestConfig) -> ExecutionCostConfig:
    return ExecutionCostConfig(
        name=f"fee_{cfg.fee_bps_per_leg:g}bps_per_leg",
        fee_bps_usdc_leg=float(cfg.fee_bps_per_leg),
        fee_bps_usdt_leg=float(cfg.fee_bps_per_leg),
        half_spread_bps_usdc_leg=float(cfg.half_spread_bps_per_leg),
        half_spread_bps_usdt_leg=float(cfg.half_spread_bps_per_leg),
        impact_k=float(cfg.impact_coeff),
        order_notional_usd=float(cfg.order_notional_usd),
        spot_short_borrow_apr=float(cfg.spot_short_borrow_apr),
    )


def compute_portfolio_one_way_cost_bps(
    prices: pd.DataFrame,
    cfg: BacktestConfig,
    *,
    liquidity: pd.DataFrame | None = None,
) -> pd.Series:
    """Exact causal one-way cost (bps) per unit of |Delta pos| via src.execution_model.

    - Track A (`2leg_direct`): sum of BTCUSDC + BTCUSDT one-way leg costs.
    - Track B (`4leg_hedged_rv`): sum of BTC legs + |hedge_weight| * (ETH legs).
    """
    track = str(cfg.track).strip().lower()
    if track not in VALID_TRACKS:
        raise ValueError(f"Unsupported track={cfg.track!r}. Expected one of {sorted(VALID_TRACKS)}.")

    exec_cfg = _to_execution_cost_config(cfg)
    if track == "4leg_hedged_rv":
        frame = compute_four_leg_cost_series(
            prices,
            target_asset=cfg.target_asset,
            hedge_asset=cfg.hedge_asset,
            hedge_weight=cfg.hedge_weight,
            cfg=exec_cfg,
            liquidity=liquidity,
        )
        return frame["one_way_four_leg_cost_bps"].rename("one_way_cost_bps")

    frame = compute_pair_cost_frame(
        prices,
        asset=cfg.target_asset,
        cfg=exec_cfg,
        liquidity=liquidity,
    )
    return frame["one_way_pair_cost_bps"].rename("one_way_cost_bps")


def compute_funding_differential(
    index: pd.DatetimeIndex,
    funding: pd.DataFrame | None,
    cfg: BacktestConfig,
) -> tuple[pd.Series, pd.Series]:
    """Return (settlement_cashflow_per_unit, causal_latest_8h_diff) for the configured track.

    For ShortPremium (q = +1: short BTCUSDC, long BTCUSDT):
      Longs pay shorts when F > 0 -> Short BTCUSDC receives +F_USDC,
      Long BTCUSDT pays -F_USDT -> net cashflow = +(F_USDC - F_USDT).
    """
    zero = pd.Series(0.0, index=index, dtype="float64")
    if funding is None or funding.empty:
        return zero.rename("funding_settlement_unit"), zero.rename("funding_diff_8h_latest")

    ta_col = f"{cfg.target_asset.upper()}{cfg.quote_a.upper()}_funding"
    tb_col = f"{cfg.target_asset.upper()}{cfg.quote_b.upper()}_funding"
    if ta_col not in funding.columns or tb_col not in funding.columns:
        return zero.rename("funding_settlement_unit"), zero.rename("funding_diff_8h_latest")

    ha_col = f"{cfg.hedge_asset.upper()}{cfg.quote_a.upper()}_funding"
    hb_col = f"{cfg.hedge_asset.upper()}{cfg.quote_b.upper()}_funding"
    hedged = str(cfg.track).strip().lower() == "4leg_hedged_rv" and {ha_col, hb_col} <= set(funding.columns)

    # Align settlement timestamps onto price index (exact timestamp match, zero elsewhere).
    # Each leg settles on its own schedule, so a missing rate on one leg never cancels the other.
    legs = [ta_col, tb_col, ha_col, hb_col] if hedged else [ta_col, tb_col]
    rates = funding[list(dict.fromkeys(legs))].apply(pd.to_numeric, errors="coerce").reindex(index)
    settled = rates.fillna(0.0)
    diff_settlement = settled[ta_col] - settled[tb_col]
    # Strictly causal latest realized 8h funding diff (available after settlement)
    known = rates.ffill()
    diff_latest = (known[ta_col] - known[tb_col]).fillna(0.0)

    if hedged:
        w = float(cfg.hedge_weight)
        diff_settlement = diff_settlement - w * (settled[ha_col] - settled[hb_col])
        diff_latest = diff_latest - w * (known[ha_col] - known[hb_col]).fillna(0.0)

    return (
        diff_settlement.rename("funding_settlement_unit"),
        diff_latest.rename("funding_diff_8h_latest"),
    )


def _pair_usd_return(
    prices: pd.DataFrame,
    asset: str,
    quote_a: str,
    quote_b: str,
    fx_rate: pd.Series,
) -> pd.Series:
    """Exact USDT/USD-numeraire return for ShortPremium (short quote_a, long quote_b).

    Proof:
      Short $1 of BTCUSDC (settled in USDC) earns -r_USDC in USDC = -r_USDC * (E_t / E_{t-1}) in USDT.
      Long  $1 of BTCUSDT (settled in USDT) earns +r_USDT in USDT.
      Net pair return = -r_USDC * (E_t / E_{t-1}) + r_USDT.

    Marks use bars where both legs have a price. The first such bar after an outage carries the
    whole move, with t-1 being the last bar before the outage.
    """
    pa = _leg_close(prices, asset, quote_a)
    pb = _leg_close(prices, asset, quote_b)
    priced = pa.notna() & pb.notna()
    mark_a = pa.where(priced).ffill()
    mark_b = pb.where(priced).ffill()
    ra = mark_a / mark_a.shift(1) - 1.0
    rb = mark_b / mark_b.shift(1) - 1.0
    fx_ratio = _fx_ratio(fx_rate.where(priced).ffill())
    return (-ra * fx_ratio + rb).fillna(0.0)


def _fx_ratio(fx_rate: pd.Series) -> pd.Series:
    """Rate change E_t / E_{t-1}, neutral until a first rate is known."""
    return (fx_rate / fx_rate.shift(1)).replace([np.inf, -np.inf], np.nan).fillna(1.0)


def extract_completed_trades(
    pos_exec: pd.Series,
    net_pnl: pd.Series,
    gross_pnl: pd.Series,
    funding_pnl: pd.Series,
    costs: pd.Series,
) -> pd.DataFrame:
    """Segment executed position series into discrete completed trades (entry cost -> exit cost)."""
    bars = zip(
        *(ser.to_numpy(dtype=np.float64).tolist() for ser in (pos_exec, net_pnl, gross_pnl, funding_pnl, costs)),
        strict=True,
    )
    idx = pos_exec.index
    n = len(idx)

    columns = ["entry_time", "exit_time", "side", "holding_bars", "peak_size", "gross_pnl", "funding_pnl", "costs", "net_pnl"]
    trades: list[tuple[Any, ...]] = []
    in_trade = False
    start_i = 0
    side = 0.0
    t_net = 0.0
    t_gross = 0.0
    t_fund = 0.0
    t_cost = 0.0
    max_abs_pos = 0.0
    prev = 0.0

    for t, (curr, pnl_t, gpnl_t, fpnl_t, cost_t) in enumerate(bars):
        curr_sign = 1.0 if curr > 0.0 else (-1.0 if curr < 0.0 else curr)

        if not in_trade:
            if curr != 0.0:
                in_trade = True
                start_i = t
                side = curr_sign
                # Entry bar t carries the entry transaction cost (gross_pnl[t] == 0)
                t_net = pnl_t
                t_gross = gpnl_t
                t_fund = fpnl_t
                t_cost = cost_t
                max_abs_pos = abs(curr)
        else:
            if curr_sign == side:
                t_net += pnl_t
                t_gross += gpnl_t
                t_fund += fpnl_t
                t_cost += cost_t
                max_abs_pos = max(max_abs_pos, abs(curr))
            elif curr == 0.0:
                # Exit bar t carries final bar return + exit transaction cost
                t_net += pnl_t
                t_gross += gpnl_t
                t_fund += fpnl_t
                t_cost += cost_t
                side_name = "ShortPremium" if side > 0 else "LongPremium"
                trades.append((start_i, t, side_name, t - start_i, max_abs_pos, t_gross, t_fund, t_cost, t_net))
                in_trade = False
            else:
                # Direct flip: split exit/entry bar cost proportionally by leg turnover
                exit_turn = abs(prev)
                entry_turn = abs(curr)
                tot_turn = max(exit_turn + entry_turn, 1e-12)
                exit_cost = cost_t * (exit_turn / tot_turn)
                entry_cost = cost_t * (entry_turn / tot_turn)
                t_gross += gpnl_t
                t_fund += fpnl_t
                t_cost += exit_cost
                t_net += gpnl_t + fpnl_t - exit_cost
                side_name = "ShortPremium" if side > 0 else "LongPremium"
                trades.append((start_i, t, side_name, t - start_i, max_abs_pos, t_gross, t_fund, t_cost, t_net))
                # Start opposite-side trade at bar t
                start_i = t
                side = curr_sign
                t_gross = 0.0
                t_fund = 0.0
                t_cost = entry_cost
                t_net = -entry_cost
                max_abs_pos = abs(curr)
        prev = curr

    if in_trade and n > 0:
        side_name = "ShortPremium" if side > 0 else "LongPremium"
        holding_bars = max(1, (n - 1) - start_i)
        trades.append((start_i, n - 1, side_name, holding_bars, max_abs_pos, t_gross, t_fund, t_cost, t_net))

    if not trades:
        return pd.DataFrame()
    ledger = pd.DataFrame(trades, columns=columns)
    for col in ("entry_time", "exit_time"):
        ledger[col] = idx[ledger[col].to_numpy()]
    return ledger


def build_trade_log(
    prices: pd.DataFrame,
    target_position: pd.Series,
    *,
    usdc_usdt_rate: pd.Series,
    cfg: BacktestConfig | None = None,
    funding: pd.DataFrame | None = None,
    liquidity: pd.DataFrame | None = None,
    one_way_cost_bps: pd.Series | None = None,
    action: pd.Series | None = None,
    bar_freq: str | None = None,
) -> pd.DataFrame:
    """Run the exact per-bar USD-numeraire account of run_tradeable_backtest, without its metrics."""
    cfg = cfg or BacktestConfig()
    track = str(cfg.track).strip().lower()
    if track not in VALID_TRACKS:
        raise ValueError(f"Unsupported track={cfg.track!r}. Expected one of {sorted(VALID_TRACKS)}.")

    idx = prices.index

    # Execution latency delay: signal at t executes at t + d close, or at the first later bar
    # where every leg trades. Until then the account keeps the position it already has.
    delay = max(0, int(cfg.execution_delay_bars))
    pos_sig = pd.to_numeric(target_position.reindex(idx), errors="coerce").fillna(0.0).clip(lower=-1.0, upper=1.0)
    fillable = pd.Series(True, index=idx)
    for asset in (cfg.target_asset, cfg.hedge_asset) if track == "4leg_hedged_rv" else (cfg.target_asset,):
        for quote in (cfg.quote_a, cfg.quote_b):
            fillable &= _traded_bars(prices, asset, quote)
    pos_exec = pos_sig.shift(delay).fillna(0.0).where(fillable).ffill().fillna(0.0).rename("pos_exec")
    pos_held = pos_exec.shift(1).fillna(0.0).rename("pos_held")

    # Exact USD/USDT numeraire rate ratio E_t / E_{t-1} (strictly causal)
    fx_rate = pd.to_numeric(usdc_usdt_rate.reindex(idx), errors="coerce").ffill().clip(lower=0.1, upper=10.0)
    fx_ratio = _fx_ratio(fx_rate)

    # Exact tradeable unit pair / 4-leg RV return
    unit_ret = _pair_usd_return(prices, cfg.target_asset, cfg.quote_a, cfg.quote_b, fx_rate)
    if track == "4leg_hedged_rv":
        hedge_ret = _pair_usd_return(prices, cfg.hedge_asset, cfg.quote_a, cfg.quote_b, fx_rate)
        unit_ret = unit_ret - float(cfg.hedge_weight) * hedge_ret

    # Optional isolated USDC collateral mark-to-market drag when holding an open position
    coll_w = max(0.0, float(cfg.usdc_collateral_weight))
    collateral_pnl = (pos_held.abs().gt(0.0).astype(np.float64) * coll_w * (fx_ratio - 1.0)).rename("collateral_pnl")

    gross_pnl = (pos_held * unit_ret + collateral_pnl).rename("gross_pnl")

    # Exact 8h funding-rate settlement cashflows (or spot short-borrow carry drag)
    if cfg.include_funding and funding is not None and not funding.empty:
        fund_unit, _ = compute_funding_differential(idx, funding, cfg)
        funding_pnl = (pos_held * fund_unit).rename("funding_pnl")
    elif cfg.spot_short_borrow_apr > 0.0:
        freq_str = bar_freq or f"{round(infer_bar_minutes(idx))}min"
        borrow_bar_bps = spot_borrow_cost_per_bar_bps(cfg.spot_short_borrow_apr, freq_str)
        n_short_legs = 1.0 + (abs(float(cfg.hedge_weight)) if track == "4leg_hedged_rv" else 0.0)
        funding_pnl = (-pos_held.abs() * n_short_legs * borrow_bar_bps * 1e-4).rename("funding_pnl")
    else:
        funding_pnl = pd.Series(0.0, index=idx, dtype="float64", name="funding_pnl")

    # Exact unified transaction costs
    if one_way_cost_bps is None:
        c1_bps = compute_portfolio_one_way_cost_bps(prices, cfg, liquidity=liquidity)
    else:
        c1_bps = pd.to_numeric(one_way_cost_bps.reindex(idx), errors="coerce").ffill().fillna(0.0).clip(lower=0.0)
        c1_bps = c1_bps.rename("one_way_cost_bps")

    turnover = pos_exec.diff().abs().fillna(pos_exec.abs()).rename("turnover")
    costs = (turnover * (c1_bps * 1e-4)).rename("costs")
    net_pnl = (gross_pnl + funding_pnl - costs).rename("net_pnl")

    # Compounded equity curve & exact percentage drawdown
    equity = (1.0 + net_pnl.clip(lower=-0.999999)).cumprod().rename("equity")
    running_peak = np.maximum(equity.cummax(), 1.0)
    drawdown = ((equity / running_peak) - 1.0).rename("drawdown")

    trade_log = pd.DataFrame(
        {
            "pos_sig": pos_sig,
            "pos_exec": pos_exec,
            "pos_held": pos_held,
            "unit_ret": unit_ret,
            "gross_pnl": gross_pnl,
            "funding_pnl": funding_pnl,
            "turnover": turnover,
            "one_way_cost_bps": c1_bps,
            "costs": costs,
            "net_pnl": net_pnl,
            "equity": equity,
            "drawdown": drawdown,
        },
        index=idx,
    )
    trade_log.index.name = "timestamp_utc"
    if action is not None:
        trade_log["action"] = action.reindex(idx).astype("object")
    return trade_log


def run_tradeable_backtest(
    prices: pd.DataFrame,
    target_position: pd.Series,
    *,
    usdc_usdt_rate: pd.Series,
    cfg: BacktestConfig | None = None,
    funding: pd.DataFrame | None = None,
    liquidity: pd.DataFrame | None = None,
    one_way_cost_bps: pd.Series | None = None,
    action: pd.Series | None = None,
    bar_freq: str | None = None,
    n_trials_dsr: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run exact tradeable USD-numeraire backtest and compute institutional metrics.

    Returns
    -------
    trade_log : per-bar DataFrame with position, gross_pnl, funding_pnl, costs, net_pnl, equity, drawdown
    trades_df : completed discrete trade ledger
    metrics   : dictionary of performance, risk, turnover, and Lo/DSR statistical metrics
    """
    cfg = cfg or BacktestConfig()
    trade_log = build_trade_log(
        prices,
        target_position,
        usdc_usdt_rate=usdc_usdt_rate,
        cfg=cfg,
        funding=funding,
        liquidity=liquidity,
        one_way_cost_bps=one_way_cost_bps,
        action=action,
        bar_freq=bar_freq,
    )
    idx = prices.index
    ppy = periods_per_year_from_freq(bar_freq or f"{round(infer_bar_minutes(idx))}min")

    pos_exec, pos_held, turnover = trade_log["pos_exec"], trade_log["pos_held"], trade_log["turnover"]
    gross_pnl, funding_pnl, costs = trade_log["gross_pnl"], trade_log["funding_pnl"], trade_log["costs"]
    net_pnl, equity, drawdown = trade_log["net_pnl"], trade_log["equity"], trade_log["drawdown"]
    c1_bps = trade_log["one_way_cost_bps"]

    trades_df = extract_completed_trades(pos_exec, net_pnl, gross_pnl, funding_pnl, costs)

    # Fixed active-bar mask: INCLUDES entry bars where turnover > 0!
    active_mask = (pos_held.abs() > 0.0) | (turnover > 0.0)
    active_ratio = float(active_mask.mean()) if len(active_mask) > 0 else 0.0
    net_active = net_pnl.loc[active_mask]

    # Full-series Lo (2002) Sharpe & DSR inference
    lo_full = lo_sharpe_inference(net_pnl, periods_per_year=ppy)
    psr_full = probabilistic_sharpe_ratio(net_pnl, inference=lo_full)
    dsr_info = deflated_sharpe_ratio(net_pnl, n_trials=n_trials_dsr, inference=lo_full)

    # Active-bar Sharpe with mathematically exact sqrt(active_ratio * ppy) scaling
    if net_active.size >= 2 and float(net_active.std(ddof=1)) > 1e-15:
        sharpe_active_bar = float(net_active.mean() / net_active.std(ddof=1))
        sharpe_active_ann = float(sharpe_active_bar * math.sqrt(max(active_ratio * ppy, 1.0)))
    else:
        sharpe_active_bar = 0.0
        sharpe_active_ann = 0.0

    # Compounded total & annualized return, Calmar, Sortino, ES95
    cum_return = float(equity.iloc[-1] - 1.0) if not equity.empty else 0.0
    horizon_days = float(max((idx[-1] - idx[0]).total_seconds(), 0.0) / 86400.0) if len(idx) > 1 else 0.0
    years = max(horizon_days / 365.25, 1.0 / 365.25)
    ann_return = float((max(equity.iloc[-1], 1e-9) ** (1.0 / years)) - 1.0) if horizon_days >= 1.0 else cum_return
    max_dd = float(drawdown.min()) if not drawdown.empty else 0.0
    calmar = float(ann_return / abs(max_dd)) if abs(max_dd) > 1e-9 else 0.0

    # Downside deviation averages over all bars, counting gains as zero
    downside = net_pnl.clip(upper=0.0).to_numpy(dtype=np.float64)
    down_std = float(np.sqrt(np.mean(np.square(downside)))) if downside.size > 0 else 0.0
    sortino_ann = float((net_pnl.mean() / down_std) * math.sqrt(ppy)) if down_std > 1e-15 else 0.0
    es95_bar_bps = float(expected_shortfall(net_pnl.to_numpy(dtype=np.float64), alpha=0.05) * 1e4)

    # Flip rates
    pos_flip_rate = float(pos_exec.ne(pos_exec.shift(1)).iloc[1:].mean()) if len(pos_exec) > 1 else 0.0
    if action is not None and len(action) > 1:
        act = action.reindex(idx).astype(str)
        decision_flip_rate = float(act.ne(act.shift(1)).iloc[1:].mean())
    else:
        decision_flip_rate = pos_flip_rate

    # Exact trade-level stats
    n_trades = len(trades_df)
    if n_trades > 0:
        trade_win_rate = float((trades_df["net_pnl"] > 0.0).mean())
        avg_trade_pnl_bps = float(trades_df["net_pnl"].mean() * 1e4)
        avg_holding_bars = float(trades_df["holding_bars"].mean())
        median_holding_bars = float(trades_df["holding_bars"].median())
    else:
        trade_win_rate = 0.0
        avg_trade_pnl_bps = 0.0
        avg_holding_bars = 0.0
        median_holding_bars = 0.0

    total_turnover = float(turnover.sum())
    ann_turnover = float(total_turnover / years) if horizon_days >= 1.0 else total_turnover
    traded_mask = turnover > 0.0
    mean_cost_bps = float(c1_bps.loc[traded_mask].mean()) if bool(traded_mask.any()) else float(c1_bps.mean())

    metrics = {
        "track": str(cfg.track).strip().lower(),
        "execution_delay_bars": max(0, int(cfg.execution_delay_bars)),
        "n_bars": len(net_pnl),
        "horizon_days": horizon_days,
        "cum_return": cum_return,
        "cum_return_bps": cum_return * 1e4,
        "gross_pnl_bps": float(gross_pnl.sum() * 1e4),
        "funding_pnl_bps": float(funding_pnl.sum() * 1e4),
        "total_costs_bps": float(costs.sum() * 1e4),
        "ann_return": ann_return,
        "sharpe_bar": lo_full["sharpe_bar"],
        "sharpe_ann": lo_full["sharpe_ann"],
        "se_sharpe_ann": lo_full["se_sharpe_ann"],
        "t_stat_lo": lo_full["t_stat_lo"],
        "p_value_lo": lo_full["p_value_lo"],
        "lrv_ratio": lo_full["lrv_ratio"],
        "psr": psr_full,
        "dsr": dsr_info["dsr"],
        "dsr_n_trials": dsr_info["n_trials"],
        "sharpe_active_bar": sharpe_active_bar,
        "sharpe_active_ann": sharpe_active_ann,
        "sortino_ann": sortino_ann,
        "max_drawdown": max_dd,
        "max_drawdown_bps": max_dd * 1e4,
        "calmar": calmar,
        "es95_bar_bps": es95_bar_bps,
        "active_ratio": active_ratio,
        "n_active_bars": int(active_mask.sum()),
        "n_trades": n_trades,
        "trade_win_rate": trade_win_rate,
        "avg_trade_pnl_bps": avg_trade_pnl_bps,
        "avg_holding_bars": avg_holding_bars,
        "median_holding_bars": median_holding_bars,
        "turnover": total_turnover,
        "ann_turnover": ann_turnover,
        "decision_flip_rate": decision_flip_rate,
        "position_flip_rate": pos_flip_rate,
        "mean_one_way_cost_bps": mean_cost_bps,
    }
    return trade_log, trades_df, metrics
