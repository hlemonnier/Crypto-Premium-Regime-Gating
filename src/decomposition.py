"""Causal cross-sectional FX factor and idiosyncratic basis decomposition.

Decomposes matched USDC/USDT perpetual or spot log-price spreads:

    p_raw(i, t) = log P(i_USDC, t) - log P(i_USDT, t)
                = f_t  (common log(USDT/USDC) stablecoin FX factor)
                + b(i, t) (asset-i idiosyncratic liquidity/carry basis)

Every estimator in this module is strictly causal (prefix-invariant at all t):
- Cross-asset FX factor uses strictly non-target assets (e.g. ETH, SOL, BNB).
- Adaptive-Q 1D Kalman filters separate common FX drift and idiosyncratic basis
  from 1-bar microstructure noise without lagging sudden stablecoin depegs.
- Standardized 1-step-ahead Kalman innovations z_t feed downstream CUSUM,
  Markov regime detection, and self-excitation models.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

VALID_FX_SOURCES = {"kalman_fused", "xsec_median", "spot_if_available"}


@dataclass(frozen=True)
class DecompositionConfig:
    target_asset: str = "BTC"
    proxy_assets: tuple[str, ...] = ("ETH", "SOL", "BNB")
    quote_a: str = "USDC"
    quote_b: str = "USDT"
    fx_source: str = "kalman_fused"
    use_spot_fx_in_kalman: bool = True
    kalman_fx_q: float = 1.0e-10
    kalman_fx_r_proxy: float = 2.5e-8
    kalman_fx_r_spot: float = 4.0e-9
    kalman_fx_adapt_z: float = 3.0
    kalman_basis_q: float = 2.5e-9
    kalman_basis_r: float = 2.5e-8
    kalman_basis_adapt_z: float = 3.5
    equilibrium_halflife_hours: float = 6.0
    vol_halflife_hours: float = 1.0
    sigma_floor: float = 1.0e-5
    min_price: float = 1.0e-12


def infer_bar_minutes(index: pd.DatetimeIndex, bar_freq: str | None = None) -> float:
    """Infer bar duration in minutes from explicit bar_freq or DatetimeIndex."""
    if bar_freq:
        td = pd.to_timedelta(bar_freq)
        if td <= pd.Timedelta(0):
            raise ValueError(f"bar_freq must be positive, got {bar_freq!r}")
        return float(td.total_seconds() / 60.0)
    if not isinstance(index, pd.DatetimeIndex) or len(index) < 2:
        return 5.0
    deltas = index.to_series().diff().dropna()
    positive = deltas[deltas > pd.Timedelta(0)]
    if positive.empty:
        return 5.0
    return float(positive.median().total_seconds() / 60.0)


def _close_col(asset: str, quote: str) -> str:
    return f"{asset.upper()}{quote.upper()}_close"


def _resolve_pair_columns(
    prices: pd.DataFrame,
    asset: str,
    quote_a: str,
    quote_b: str,
) -> tuple[str, str] | None:
    ca = _close_col(asset, quote_a)
    cb = _close_col(asset, quote_b)
    if ca in prices.columns and cb in prices.columns:
        return ca, cb
    # Compatibility fallback for simple symbol columns like BTCUSDC / BTCUSDT
    sa = f"{asset.upper()}{quote_a.upper()}"
    sb = f"{asset.upper()}{quote_b.upper()}"
    if sa in prices.columns and sb in prices.columns:
        return sa, sb
    return None


def compute_log_spread(
    prices: pd.DataFrame,
    asset: str,
    *,
    quote_a: str = "USDC",
    quote_b: str = "USDT",
    min_price: float = 1.0e-12,
) -> pd.Series:
    """Compute log(P_{asset,quote_a}) - log(P_{asset,quote_b}) with strict validation."""
    cols = _resolve_pair_columns(prices, asset, quote_a, quote_b)
    if cols is None:
        raise KeyError(
            f"Missing matched {quote_a}/{quote_b} columns for asset={asset!r}. "
            f"Expected {_close_col(asset, quote_a)} and {_close_col(asset, quote_b)}."
        )
    pa = pd.to_numeric(prices[cols[0]], errors="coerce").astype(float)
    pb = pd.to_numeric(prices[cols[1]], errors="coerce").astype(float)
    valid = pa.gt(min_price) & pb.gt(min_price)
    spread = pd.Series(np.nan, index=prices.index, dtype="float64", name=f"{asset.upper()}_spread")
    spread.loc[valid] = np.log(pa.loc[valid]) - np.log(pb.loc[valid])
    return spread


def adaptive_kalman_1d(
    observations: np.ndarray,
    *,
    q_base: float,
    r_obs: np.ndarray | float,
    adapt_z: float = 3.0,
    sigma_floor: float = 1.0e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal 1D random-walk Kalman filter with innovation-gated adaptive Q.

    State: x_t = x_{t-1} + eta_t,  Var(eta_t) = q_t
    Obs:   y_t = x_t + eps_t,      Var(eps_t) = r_t

    When |y_t - x_{t|t-1}| / sqrt(P_{t|t-1} + r_t) > adapt_z, q_t is causally
    expanded to match the observed shock variance so abrupt regime/depeg jumps
    are tracked immediately rather than lagged.

    Returns
    -------
    x_filt : filtered state x_{t|t}
    x_pred : one-step-ahead predicted state x_{t|t-1}
    p_filt : filtered state variance P_{t|t}
    innov  : one-step-ahead innovation y_t - x_{t|t-1}
    z_innov: standardized innovation (y_t - x_{t|t-1}) / sqrt(S_t)
    """
    y = np.asarray(observations, dtype=np.float64)
    n = y.shape[0]
    if np.ndim(r_obs) == 0:
        r_arr = np.full(n, max(float(r_obs), 1e-16), dtype=np.float64)
    else:
        r_arr = np.maximum(np.asarray(r_obs, dtype=np.float64), 1e-16)

    q0 = max(float(q_base), 1e-16)
    adapt_sq = max(float(adapt_z), 1.0) ** 2
    s_floor_sq = max(float(sigma_floor), 1e-12) ** 2

    x_filt = np.full(n, np.nan, dtype=np.float64)
    x_pred = np.full(n, np.nan, dtype=np.float64)
    p_filt = np.full(n, np.nan, dtype=np.float64)
    innov = np.full(n, np.nan, dtype=np.float64)
    z_innov = np.full(n, np.nan, dtype=np.float64)

    initialized = False
    x_curr = 0.0
    p_curr = 0.0

    for t in range(n):
        yt = y[t]
        rt = r_arr[t]
        if not np.isfinite(rt):
            rt = max(float(np.nanmedian(r_arr[: t + 1])) if t > 0 else 1e-8, 1e-16)

        if not initialized:
            if np.isfinite(yt):
                x_curr = yt
                p_curr = rt
                x_filt[t] = x_curr
                x_pred[t] = yt
                p_filt[t] = p_curr
                innov[t] = 0.0
                z_innov[t] = 0.0
                initialized = True
            continue

        # Predict step
        x_p = x_curr
        p_p = p_curr + q0
        x_pred[t] = x_p

        if not np.isfinite(yt):
            x_curr = x_p
            p_curr = p_p
            x_filt[t] = x_curr
            p_filt[t] = p_curr
            continue

        v = yt - x_p
        s_base = max(p_p + rt, s_floor_sq)
        nis = (v * v) / s_base

        # Innovation-gated adaptive Q (strictly causal: uses only current v)
        if nis > adapt_sq:
            q_eff = max(q0, (v * v) - rt)
            p_p = p_curr + q_eff

        s_eff = max(p_p + rt, s_floor_sq)
        k_gain = p_p / s_eff
        x_curr = x_p + k_gain * v
        p_curr = max((1.0 - k_gain) * p_p, 1e-16)

        x_filt[t] = x_curr
        p_filt[t] = p_curr
        innov[t] = v
        # Report z_innov normalized against the pre-adaptation predictive scale
        z_innov[t] = v / math.sqrt(s_base)

    return x_filt, x_pred, p_filt, innov, z_innov


def _kalman_fuse_fx(
    proxy_matrix: np.ndarray,
    spot_fx: np.ndarray,
    *,
    use_spot: bool,
    q_base: float,
    r_proxy: float,
    r_spot: float,
    adapt_z: float,
    sigma_floor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Causal multi-sensor 1D Kalman fusion of cross-asset spreads and optional spot FX.

    At each bar t, combines available non-target asset spreads (via robust
    cross-sectional median with variance r_proxy / n_valid) and, when present,
    the direct USDCUSDT spot log-rate (with variance r_spot).
    """
    n = proxy_matrix.shape[0]
    q0 = max(float(q_base), 1e-16)
    rp = max(float(r_proxy), 1e-16)
    rs = max(float(r_spot), 1e-16)
    adapt_sq = max(float(adapt_z), 1.0) ** 2
    s_floor_sq = max(float(sigma_floor), 1e-12) ** 2

    x_filt = np.full(n, np.nan, dtype=np.float64)
    x_pred = np.full(n, np.nan, dtype=np.float64)
    p_filt = np.full(n, np.nan, dtype=np.float64)
    z_innov = np.full(n, np.nan, dtype=np.float64)

    initialized = False
    x_curr = 0.0
    p_curr = 0.0

    for t in range(n):
        row = proxy_matrix[t]
        valid_proxies = row[np.isfinite(row)]
        has_proxy = valid_proxies.size > 0
        y_proxy = float(np.median(valid_proxies)) if has_proxy else np.nan
        r_p_eff = rp / max(1, valid_proxies.size) if has_proxy else np.nan

        y_spot = float(spot_fx[t]) if (use_spot and np.isfinite(spot_fx[t])) else np.nan
        has_spot = np.isfinite(y_spot)

        # Precision-weighted composite measurement when both are present
        if has_proxy and has_spot:
            inv_r = (1.0 / r_p_eff) + (1.0 / rs)
            r_eff = 1.0 / inv_r
            y_eff = ((y_proxy / r_p_eff) + (y_spot / rs)) * r_eff
        elif has_spot:
            y_eff = y_spot
            r_eff = rs
        elif has_proxy:
            y_eff = y_proxy
            r_eff = r_p_eff
        else:
            y_eff = np.nan
            r_eff = rp

        if not initialized:
            if np.isfinite(y_eff):
                x_curr = y_eff
                p_curr = r_eff
                x_filt[t] = x_curr
                x_pred[t] = y_eff
                p_filt[t] = p_curr
                z_innov[t] = 0.0
                initialized = True
            continue

        x_p = x_curr
        p_p = p_curr + q0
        x_pred[t] = x_p

        if not np.isfinite(y_eff):
            x_curr = x_p
            p_curr = p_p
            x_filt[t] = x_curr
            p_filt[t] = p_curr
            continue

        v = y_eff - x_p
        s_base = max(p_p + r_eff, s_floor_sq)
        if (v * v) / s_base > adapt_sq:
            q_eff = max(q0, (v * v) - r_eff)
            p_p = p_curr + q_eff

        s_eff = max(p_p + r_eff, s_floor_sq)
        k_gain = p_p / s_eff
        x_curr = x_p + k_gain * v
        p_curr = max((1.0 - k_gain) * p_p, 1e-16)

        x_filt[t] = x_curr
        p_filt[t] = p_curr
        z_innov[t] = v / math.sqrt(s_base)

    return x_filt, x_pred, p_filt, z_innov


def decompose_premium(
    prices: pd.DataFrame,
    cfg: DecompositionConfig | None = None,
    *,
    bar_freq: str | None = None,
) -> pd.DataFrame:
    """Run strictly causal FX + idiosyncratic basis decomposition.

    Parameters
    ----------
    prices : DataFrame conforming to the shared market data contract.
    cfg    : DecompositionConfig.
    bar_freq: Optional pandas frequency string (e.g. '1min', '5min').

    Returns
    -------
    DataFrame indexed identically to ``prices`` containing:
    - p_raw            : raw target spread log(BTCUSDC) - log(BTCUSDT)
    - fx_xsec          : zero-lag cross-asset median spread (non-target assets)
    - fx_xsec_disp     : cross-sectional MAD across non-target proxy spreads
    - fx_proxy_count   : number of valid non-target proxy spreads at bar t
    - fx_spot          : -log(USDCUSDT_close) when spot FX is available, else NaN
    - fx_hat           : selected causal FX factor estimate
    - fx_std           : causal Kalman posterior std of FX factor
    - fx_z_innov       : standardized 1-step FX innovation
    - basis_raw        : p_raw - fx_hat (idiosyncratic target basis)
    - basis_smooth     : Kalman-denoised idiosyncratic basis b_{t|t}
    - basis_pred       : one-step-ahead predicted basis b_{t|t-1}
    - basis_equilibrium: slow causal EWMA equilibrium of basis_smooth
    - basis_dislocation: basis_smooth - basis_equilibrium (tradeable mispricing)
    - basis_innov      : basis_raw - basis_pred
    - basis_vol        : causal EWMA volatility of basis changes (log units)
    - z_innov          : standardized 1-step Kalman innovation of basis_raw
    - usdc_usdt_rate   : causal USDC/USDT exchange rate estimate exp(-fx_hat)
    """
    cfg = cfg or DecompositionConfig()
    fx_source = str(cfg.fx_source).strip().lower()
    if fx_source not in VALID_FX_SOURCES:
        raise ValueError(f"Unsupported fx_source={cfg.fx_source!r}. Expected one of {sorted(VALID_FX_SOURCES)}.")

    if not isinstance(prices.index, pd.DatetimeIndex):
        raise TypeError("prices must have a UTC DatetimeIndex.")

    bar_minutes = infer_bar_minutes(prices.index, bar_freq=bar_freq)
    p_raw = compute_log_spread(
        prices,
        cfg.target_asset,
        quote_a=cfg.quote_a,
        quote_b=cfg.quote_b,
        min_price=cfg.min_price,
    ).rename("p_raw")

    # Build strictly non-target cross-asset proxy spreads
    target_upper = cfg.target_asset.upper()
    proxy_cols: dict[str, pd.Series] = {}
    for asset in cfg.proxy_assets:
        a = str(asset).upper()
        if a == target_upper:
            continue
        if _resolve_pair_columns(prices, a, cfg.quote_a, cfg.quote_b) is not None:
            proxy_cols[a] = compute_log_spread(
                prices,
                a,
                quote_a=cfg.quote_a,
                quote_b=cfg.quote_b,
                min_price=cfg.min_price,
            )

    if not proxy_cols:
        raise ValueError(
            f"No non-target cross-asset proxy pairs found for target={cfg.target_asset!r}. "
            f"Checked proxy_assets={list(cfg.proxy_assets)}."
        )

    proxy_df = pd.DataFrame(proxy_cols, index=prices.index)
    proxy_arr = proxy_df.to_numpy(dtype=np.float64)
    fx_proxy_count = proxy_df.notna().sum(axis=1).astype(int).rename("fx_proxy_count")
    fx_xsec = proxy_df.median(axis=1, skipna=True).rename("fx_xsec")

    # Cross-sectional MAD dispersion across proxy pairs
    abs_dev_xsec = proxy_df.sub(fx_xsec, axis=0).abs()
    fx_xsec_disp = (1.4826 * abs_dev_xsec.median(axis=1, skipna=True)).fillna(0.0).rename("fx_xsec_disp")

    # Direct USDCUSDT spot FX reference when available:
    # USDCUSDT is USDT per 1 USDC -> log(USDT/USDC) = -log(USDCUSDT_close)
    fx_spot = pd.Series(np.nan, index=prices.index, dtype="float64", name="fx_spot")
    for spot_col in ("USDCUSDT_close", "USDCUSDT"):
        if spot_col in prices.columns:
            spot_px = pd.to_numeric(prices[spot_col], errors="coerce").astype(float)
            valid_spot = spot_px.gt(cfg.min_price)
            fx_spot.loc[valid_spot] = -np.log(spot_px.loc[valid_spot])
            break

    # Causal Kalman fusion of FX factor
    fx_kf_filt, _, fx_kf_p, fx_kf_z = _kalman_fuse_fx(
        proxy_arr,
        fx_spot.to_numpy(dtype=np.float64),
        use_spot=bool(cfg.use_spot_fx_in_kalman),
        q_base=cfg.kalman_fx_q,
        r_proxy=cfg.kalman_fx_r_proxy,
        r_spot=cfg.kalman_fx_r_spot,
        adapt_z=cfg.kalman_fx_adapt_z,
        sigma_floor=cfg.sigma_floor,
    )

    if fx_source == "xsec_median":
        fx_hat = fx_xsec.copy().rename("fx_hat")
    elif fx_source == "spot_if_available":
        fx_hat = fx_spot.combine_first(fx_xsec).rename("fx_hat")
    else:
        fx_hat = pd.Series(fx_kf_filt, index=prices.index, dtype="float64", name="fx_hat")

    fx_std = pd.Series(np.sqrt(np.maximum(fx_kf_p, 0.0)), index=prices.index, dtype="float64", name="fx_std")
    fx_z_innov = pd.Series(fx_kf_z, index=prices.index, dtype="float64", name="fx_z_innov")

    # Idiosyncratic target basis
    basis_raw = (p_raw - fx_hat).rename("basis_raw")

    # Causal Kalman filter on idiosyncratic basis (separates persistent basis from 1-bar bounce)
    b_filt, b_pred, _, b_innov, b_z_raw = adaptive_kalman_1d(
        basis_raw.to_numpy(dtype=np.float64),
        q_base=cfg.kalman_basis_q,
        r_obs=cfg.kalman_basis_r,
        adapt_z=cfg.kalman_basis_adapt_z,
        sigma_floor=cfg.sigma_floor,
    )
    basis_smooth = pd.Series(b_filt, index=prices.index, dtype="float64", name="basis_smooth")
    basis_pred = pd.Series(b_pred, index=prices.index, dtype="float64", name="basis_pred")
    basis_innov = pd.Series(b_innov, index=prices.index, dtype="float64", name="basis_innov")

    # Causal EWMA scale of innovations (adapts smoothly to episode volatility)
    vol_hl_bars = max(2.0, (float(cfg.vol_halflife_hours) * 60.0) / bar_minutes)
    innov_var_ewma = basis_innov.pow(2).ewm(halflife=vol_hl_bars, adjust=False, min_periods=5).mean().shift(1)
    innov_sigma = np.sqrt(innov_var_ewma).clip(lower=cfg.sigma_floor)
    # Fall back cleanly to Kalman predictive std during initial warmup
    fallback_z = pd.Series(b_z_raw, index=prices.index, dtype="float64")
    z_innov = (basis_innov / innov_sigma).where(innov_sigma.notna(), fallback_z).rename("z_innov")

    # Causal EWMA volatility of basis first differences (in log-return units)
    db = basis_raw.diff()
    basis_vol = (
        np.sqrt(db.pow(2).ewm(halflife=vol_hl_bars, adjust=False, min_periods=5).mean())
        .clip(lower=cfg.sigma_floor)
        .rename("basis_vol")
    )

    # Slow structural equilibrium of the basis (captures persistent venue/funding skew)
    eq_hl_bars = max(4.0, (float(cfg.equilibrium_halflife_hours) * 60.0) / bar_minutes)
    basis_equilibrium = (
        basis_smooth.ewm(halflife=eq_hl_bars, adjust=False, min_periods=1)
        .mean()
        .shift(1)
        .fillna(0.0)
        .rename("basis_equilibrium")
    )
    basis_dislocation = (basis_smooth - basis_equilibrium).rename("basis_dislocation")

    # Causal USDC/USDT exchange rate for exact numeraire accounting
    # Prefer direct spot USDCUSDT when present, otherwise cross-asset implied exp(-fx_hat).
    # A missing observation keeps the last rate. It stays NaN until a first rate is known.
    spot_rate = np.exp(-fx_spot)
    implied_rate = np.exp(-fx_hat)
    usdc_usdt_rate = spot_rate.combine_first(implied_rate).ffill().rename("usdc_usdt_rate")

    return pd.DataFrame(
        {
            "p_raw": p_raw,
            "fx_xsec": fx_xsec,
            "fx_xsec_disp": fx_xsec_disp,
            "fx_proxy_count": fx_proxy_count,
            "fx_spot": fx_spot,
            "fx_hat": fx_hat,
            "fx_std": fx_std,
            "fx_z_innov": fx_z_innov,
            "basis_raw": basis_raw,
            "basis_smooth": basis_smooth,
            "basis_pred": basis_pred,
            "basis_equilibrium": basis_equilibrium,
            "basis_dislocation": basis_dislocation,
            "basis_innov": basis_innov,
            "basis_vol": basis_vol,
            "z_innov": z_innov,
            "usdc_usdt_rate": usdc_usdt_rate,
        },
        index=prices.index,
    )
