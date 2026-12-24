"""Transparent microstructure transaction-cost and market-impact model.

Replaces the circular, corrupted Binance bookDepth linear-interpolation curve with an
explicit, unit-consistent economic cost model:

    one_way_leg_cost_bps(t) =
        fee_bps_per_leg
        + (half_spread_bps_per_leg + impact_k * sigma_bar_bps(t) * sqrt(Q / bar_adv_usd(t)))
          * liquidity_multiplier(t)

Unit conventions (explicit to prevent 2x mismatches):
- `one_way_leg_cost_bps`: cost in bps for executing ONE leg, ONE way (e.g., buy BTCUSDC).
- `one_way_pair_cost_bps`: cost in bps per unit `|delta_pos|` for a 2-leg pair
  (BTCUSDC + BTCUSDT simultaneously, i.e., `leg_usdc + leg_usdt`).
  When used in a backtest with `turnover = |pos_t - pos_{t-1}|`:
    * Opening `0 -> +1` (`turnover = 1`) pays `1 * one_way_pair_cost_bps`.
    * Closing `+1 -> 0` (`turnover = 1`) pays `1 * one_way_pair_cost_bps`.
    * Full round-trip (`0 -> +1 -> 0`, `turnover = 2`) pays `2 * one_way_pair_cost_bps`.
- `roundtrip_pair_cost_bps`: exact full round-trip cost (`2 * one_way_pair_cost_bps`).
- All volatility, ADV, and depth-telemetry baselines are computed strictly causally (`.shift(1)`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ExecutionCostConfig:
    """Parameterized microstructure cost and square-root impact specification."""

    name: str = "binance_usdm_vip_maker_taker"
    venue: str = "binance"
    market_type: str = "usdm_perp"
    # Per-leg, one-way execution fees (bps). Separate USDC/USDT fields allow realistic
    # modeling of Binance's lower USDC-margined fee tiers when applicable.
    fee_bps_usdc_leg: float = 1.0
    fee_bps_usdt_leg: float = 1.0
    # Per-leg half bid-ask spread + queue/adverse-selection friction (bps).
    half_spread_bps_usdc_leg: float = 0.15
    half_spread_bps_usdt_leg: float = 0.10
    # Square-root market impact coefficient (dimensionless, ~0.2-0.5 empirically).
    impact_k: float = 0.25
    # Representative strategy clip size in USD notional per leg for capacity/impact scaling.
    order_notional_usd: float = 100_000.0
    # Causal rolling windows (in bars) for bar volatility & bar dollar volume (ADV proxy).
    vol_window_bars: int = 72
    adv_window_bars: int = 72
    min_periods: int = 12
    # Lower floor on bar dollar volume (USD) to avoid division blow-ups in thin bars.
    adv_floor_usd: float = 250_000.0
    # Liquidity-regime scaling from sanitized ±1% depth telemetry (optional).
    depth_window_bars: int = 288
    depth_exponent: float = 0.5
    max_liquidity_multiplier: float = 3.0
    # Annualized short-borrow rate for spot venues (0.0 for perpetuals, which use funding).
    spot_short_borrow_apr: float = 0.0
    # Optional additive USDC<->USDT stablecoin rebalancing cost amortized per round-trip (bps).
    stablecoin_rebalance_bps_roundtrip: float = 0.0


EXECUTION_PRESETS: dict[str, ExecutionCostConfig] = {
    # Institutional maker-USDC / taker-USDT or VIP hybrid on Binance USD-M perps
    "binance_usdm_vip_maker_taker": ExecutionCostConfig(
        name="binance_usdm_vip_maker_taker",
        venue="binance",
        market_type="usdm_perp",
        fee_bps_usdc_leg=0.0,
        fee_bps_usdt_leg=2.0,
        half_spread_bps_usdc_leg=0.15,
        half_spread_bps_usdt_leg=0.10,
        impact_k=0.25,
        order_notional_usd=100_000.0,
    ),
    # Institutional VIP9 pure taker on both legs (Binance USD-M VIP9 taker ~1.7 bps/leg)
    "binance_usdm_vip9_taker": ExecutionCostConfig(
        name="binance_usdm_vip9_taker",
        venue="binance",
        market_type="usdm_perp",
        fee_bps_usdc_leg=1.7,
        fee_bps_usdt_leg=1.7,
        half_spread_bps_usdc_leg=0.20,
        half_spread_bps_usdt_leg=0.15,
        impact_k=0.30,
        order_notional_usd=100_000.0,
    ),
    # Standard retail/VIP0 taker on Binance USD-M perps (4 bps USDC, 5 bps USDT)
    "binance_usdm_regular_taker": ExecutionCostConfig(
        name="binance_usdm_regular_taker",
        venue="binance",
        market_type="usdm_perp",
        fee_bps_usdc_leg=4.0,
        fee_bps_usdt_leg=5.0,
        half_spread_bps_usdc_leg=0.25,
        half_spread_bps_usdt_leg=0.15,
        impact_k=0.35,
        order_notional_usd=100_000.0,
    ),
    # Optimistic maker-only benchmark (0 bps USDC promo, 1 bps USDT, queue/adverse-selection friction)
    "binance_usdm_maker_only": ExecutionCostConfig(
        name="binance_usdm_maker_only",
        venue="binance",
        market_type="usdm_perp",
        fee_bps_usdc_leg=0.0,
        fee_bps_usdt_leg=1.0,
        half_spread_bps_usdc_leg=0.20,
        half_spread_bps_usdt_leg=0.15,
        impact_k=0.15,
        order_notional_usd=100_000.0,
    ),
    # Bybit Spot VIP/Pro (2 bps/leg + wider spot spread + 5% APR short margin borrow)
    "bybit_spot_vip": ExecutionCostConfig(
        name="bybit_spot_vip",
        venue="bybit",
        market_type="spot",
        fee_bps_usdc_leg=2.0,
        fee_bps_usdt_leg=2.0,
        half_spread_bps_usdc_leg=1.0,
        half_spread_bps_usdt_leg=0.5,
        impact_k=0.40,
        order_notional_usd=50_000.0,
        spot_short_borrow_apr=0.05,
    ),
    # Bybit Spot Regular (10 bps/leg + 8% APR short margin borrow)
    "bybit_spot_regular": ExecutionCostConfig(
        name="bybit_spot_regular",
        venue="bybit",
        market_type="spot",
        fee_bps_usdc_leg=10.0,
        fee_bps_usdt_leg=10.0,
        half_spread_bps_usdc_leg=1.5,
        half_spread_bps_usdt_leg=0.75,
        impact_k=0.50,
        order_notional_usd=50_000.0,
        spot_short_borrow_apr=0.08,
    ),
}


def get_execution_preset(name: str) -> ExecutionCostConfig:
    """Return a named execution cost preset."""
    key = str(name).strip()
    if key not in EXECUTION_PRESETS:
        raise KeyError(f"Unknown execution preset {name!r}. Available: {sorted(EXECUTION_PRESETS)}")
    return EXECUTION_PRESETS[key]


def make_fee_sensitivity_config(
    fee_bps_per_leg: float,
    *,
    base: ExecutionCostConfig | None = None,
    half_spread_bps_per_leg: float | None = None,
    order_notional_usd: float | None = None,
    impact_k: float | None = None,
) -> ExecutionCostConfig:
    """Build a symmetric per-leg fee config for fee/capacity sensitivity sweeps."""
    ref = base or EXECUTION_PRESETS["binance_usdm_vip_maker_taker"]
    fee = max(0.0, float(fee_bps_per_leg))
    return ExecutionCostConfig(
        name=f"fee_{fee:g}bps_per_leg",
        venue=ref.venue,
        market_type=ref.market_type,
        fee_bps_usdc_leg=fee,
        fee_bps_usdt_leg=fee,
        half_spread_bps_usdc_leg=ref.half_spread_bps_usdc_leg if half_spread_bps_per_leg is None else max(0.0, float(half_spread_bps_per_leg)),
        half_spread_bps_usdt_leg=ref.half_spread_bps_usdt_leg if half_spread_bps_per_leg is None else max(0.0, float(half_spread_bps_per_leg)),
        impact_k=ref.impact_k if impact_k is None else max(0.0, float(impact_k)),
        order_notional_usd=ref.order_notional_usd if order_notional_usd is None else max(0.0, float(order_notional_usd)),
        vol_window_bars=ref.vol_window_bars,
        adv_window_bars=ref.adv_window_bars,
        min_periods=ref.min_periods,
        adv_floor_usd=ref.adv_floor_usd,
        depth_window_bars=ref.depth_window_bars,
        depth_exponent=ref.depth_exponent,
        max_liquidity_multiplier=ref.max_liquidity_multiplier,
        spot_short_borrow_apr=ref.spot_short_borrow_apr,
        stablecoin_rebalance_bps_roundtrip=ref.stablecoin_rebalance_bps_roundtrip,
    )


def _causal_bar_sigma_bps(close: pd.Series, *, window: int, min_periods: int) -> pd.Series:
    """Strictly causal rolling bar return volatility in bps (lagged by 1 bar)."""
    c = pd.to_numeric(close, errors="coerce").clip(lower=1e-12)
    ret_bps = np.log(c).diff() * 1e4
    sigma = ret_bps.rolling(window=max(2, int(window)), min_periods=max(2, int(min_periods))).std(ddof=0).shift(1)
    # Expanding fallback for early warmup bars, strictly lagged
    fallback = ret_bps.expanding(min_periods=2).std(ddof=0).shift(1)
    sigma = sigma.fillna(fallback).fillna(0.0).clip(lower=0.0)
    return sigma


def _causal_bar_adv_usd(
    close: pd.Series,
    volume: pd.Series | None,
    quote_volume: pd.Series | None,
    *,
    window: int,
    min_periods: int,
    floor_usd: float,
) -> pd.Series:
    """Strictly causal rolling median bar dollar volume in USD (lagged by 1 bar)."""
    if quote_volume is not None:
        dollar_vol = pd.to_numeric(quote_volume, errors="coerce").clip(lower=0.0)
    elif volume is not None:
        dollar_vol = (
            pd.to_numeric(close, errors="coerce").clip(lower=0.0)
            * pd.to_numeric(volume, errors="coerce").clip(lower=0.0)
        )
    else:
        return pd.Series(float(floor_usd), index=close.index, dtype=float)

    adv = dollar_vol.rolling(window=max(2, int(window)), min_periods=max(2, int(min_periods))).median().shift(1)
    # The expanding fallback only fills missing rolling values, so it stops at the last one
    n_fallback = int(np.flatnonzero(adv.isna().to_numpy()).max(initial=-1)) + 1
    fallback = dollar_vol.iloc[:n_fallback].expanding(min_periods=1).median().shift(1)
    adv = adv.fillna(fallback).fillna(float(floor_usd)).clip(lower=float(max(1.0, floor_usd)))
    return adv


def _causal_liquidity_multiplier(
    depth_usd: pd.Series | None,
    *,
    index: pd.Index,
    window: int,
    min_periods: int,
    exponent: float,
    max_multiplier: float,
) -> pd.Series:
    """Causal stress-liquidity multiplier derived from sanitized ±1% depth telemetry.

    When current lagged depth drops below its rolling baseline median, spreads and impact
    scale up by `(baseline_depth / lagged_depth) ** exponent`, clipped to `[1.0, max_multiplier]`.
    """
    if depth_usd is None or depth_usd.empty:
        return pd.Series(1.0, index=index, dtype=float)

    d = pd.to_numeric(depth_usd.reindex(index), errors="coerce").where(lambda s: s > 0.0)
    lagged = d.shift(1)
    baseline = lagged.rolling(window=max(5, int(window)), min_periods=max(2, int(min_periods))).median()
    ratio = (baseline / lagged).replace([np.inf, -np.inf], np.nan)
    mult = np.power(ratio.clip(lower=1.0), max(0.0, float(exponent)))
    return mult.fillna(1.0).clip(lower=1.0, upper=max(1.0, float(max_multiplier)))


def compute_leg_one_way_cost_frame(
    prices: pd.DataFrame,
    *,
    symbol: str,
    fee_bps: float,
    half_spread_bps: float,
    cfg: ExecutionCostConfig,
    liquidity: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute strictly causal one-way single-leg execution cost breakdown in bps."""
    close_col = f"{symbol}_close"
    if close_col not in prices.columns:
        raise KeyError(f"Missing required column {close_col!r} in prices DataFrame.")

    close = prices[close_col]
    vol = prices[f"{symbol}_volume"] if f"{symbol}_volume" in prices.columns else None
    qvol = prices[f"{symbol}_quote_volume"] if f"{symbol}_quote_volume" in prices.columns else None

    sigma_bps = _causal_bar_sigma_bps(close, window=cfg.vol_window_bars, min_periods=cfg.min_periods)
    adv_usd = _causal_bar_adv_usd(
        close,
        vol,
        qvol,
        window=cfg.adv_window_bars,
        min_periods=cfg.min_periods,
        floor_usd=cfg.adv_floor_usd,
    )

    depth_col = f"{symbol}_depth_1pct_usd"
    depth_series = liquidity[depth_col] if (liquidity is not None and depth_col in liquidity.columns) else None
    liq_mult = _causal_liquidity_multiplier(
        depth_series,
        index=prices.index,
        window=cfg.depth_window_bars,
        min_periods=cfg.min_periods,
        exponent=cfg.depth_exponent,
        max_multiplier=cfg.max_liquidity_multiplier,
    )

    participation = max(0.0, float(cfg.order_notional_usd)) / adv_usd
    impact_raw = float(max(0.0, cfg.impact_k)) * sigma_bps * np.sqrt(participation)
    spread_eff = float(max(0.0, half_spread_bps)) * liq_mult
    impact_eff = impact_raw * liq_mult
    fee_series = pd.Series(float(max(0.0, fee_bps)), index=prices.index, dtype=float)
    total = fee_series + spread_eff + impact_eff

    return pd.DataFrame(
        {
            "fee_bps": fee_series,
            "half_spread_bps": spread_eff,
            "impact_bps": impact_eff,
            "liquidity_mult": liq_mult,
            "sigma_bar_bps": sigma_bps,
            "bar_adv_usd": adv_usd,
            "one_way_leg_cost_bps": total,
        },
        index=prices.index,
    )


def compute_pair_cost_frame(
    prices: pd.DataFrame,
    *,
    asset: str = "BTC",
    cfg: ExecutionCostConfig | None = None,
    liquidity: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute strictly causal 2-leg pair execution costs (per unit |delta_pos| and round-trip).

    Returns DataFrame indexed by `prices.index` with columns:
    - `one_way_usdc_leg_bps`, `one_way_usdt_leg_bps`
    - `one_way_pair_fee_bps`, `one_way_pair_spread_bps`, `one_way_pair_impact_bps`
    - `one_way_pair_cost_bps`  (multiply by `turnover = |delta_pos|` in backtest)
    - `roundtrip_pair_cost_bps` (= `2 * one_way_pair_cost_bps`, use for entry deadband comparison!)
    - `liquidity_mult`
    """
    cost_cfg = cfg or EXECUTION_PRESETS["binance_usdm_vip_maker_taker"]
    root = str(asset).upper()
    usdc_leg = compute_leg_one_way_cost_frame(
        prices,
        symbol=f"{root}USDC",
        fee_bps=cost_cfg.fee_bps_usdc_leg,
        half_spread_bps=cost_cfg.half_spread_bps_usdc_leg,
        cfg=cost_cfg,
        liquidity=liquidity,
    )
    usdt_leg = compute_leg_one_way_cost_frame(
        prices,
        symbol=f"{root}USDT",
        fee_bps=cost_cfg.fee_bps_usdt_leg,
        half_spread_bps=cost_cfg.half_spread_bps_usdt_leg,
        cfg=cost_cfg,
        liquidity=liquidity,
    )

    rebal_one_way = 0.5 * max(0.0, float(cost_cfg.stablecoin_rebalance_bps_roundtrip))
    one_way_pair = usdc_leg["one_way_leg_cost_bps"] + usdt_leg["one_way_leg_cost_bps"] + rebal_one_way

    return pd.DataFrame(
        {
            "one_way_usdc_leg_bps": usdc_leg["one_way_leg_cost_bps"],
            "one_way_usdt_leg_bps": usdt_leg["one_way_leg_cost_bps"],
            "one_way_pair_fee_bps": usdc_leg["fee_bps"] + usdt_leg["fee_bps"],
            "one_way_pair_spread_bps": usdc_leg["half_spread_bps"] + usdt_leg["half_spread_bps"],
            "one_way_pair_impact_bps": usdc_leg["impact_bps"] + usdt_leg["impact_bps"],
            "one_way_pair_cost_bps": one_way_pair,
            "roundtrip_pair_cost_bps": 2.0 * one_way_pair,
            "liquidity_mult": 0.5 * (usdc_leg["liquidity_mult"] + usdt_leg["liquidity_mult"]),
        },
        index=prices.index,
    )


def compute_four_leg_cost_series(
    prices: pd.DataFrame,
    *,
    target_asset: str = "BTC",
    hedge_asset: str = "ETH",
    hedge_weight: float | pd.Series = 1.0,
    cfg: ExecutionCostConfig | None = None,
    liquidity: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute strictly causal 4-leg hedged spread costs `(target_pair - w * hedge_pair)`."""
    target_costs = compute_pair_cost_frame(prices, asset=target_asset, cfg=cfg, liquidity=liquidity)
    hedge_costs = compute_pair_cost_frame(prices, asset=hedge_asset, cfg=cfg, liquidity=liquidity)
    w_abs = (
        pd.to_numeric(hedge_weight, errors="coerce").reindex(prices.index).abs().fillna(0.0)
        if isinstance(hedge_weight, pd.Series)
        else abs(float(hedge_weight))
    )
    one_way = target_costs["one_way_pair_cost_bps"] + w_abs * hedge_costs["one_way_pair_cost_bps"]
    return pd.DataFrame(
        {
            "one_way_four_leg_cost_bps": one_way,
            "roundtrip_four_leg_cost_bps": 2.0 * one_way,
            "target_one_way_pair_cost_bps": target_costs["one_way_pair_cost_bps"],
            "hedge_one_way_pair_cost_bps": hedge_costs["one_way_pair_cost_bps"],
        },
        index=prices.index,
    )


def spot_borrow_cost_per_bar_bps(borrow_apr: float, bar_freq: str) -> float:
    """Convert annualized spot short-borrow APR (e.g., 0.05 = 5%) to bps per bar."""
    apr = max(0.0, float(borrow_apr))
    if apr == 0.0:
        return 0.0
    seconds = pd.to_timedelta(bar_freq).total_seconds()
    bars_per_year = (365.25 * 24.0 * 3600.0) / seconds
    return float((apr * 1e4) / bars_per_year)
