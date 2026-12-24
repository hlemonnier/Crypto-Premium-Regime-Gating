"""Carry- and cost-aware optimal control policy with hysteresis no-trade bands.

Economic formulation:
- Position q_t in [-1, 1]:
    q_t > 0: ShortPremium (short BTCUSDC, long BTCUSDT)
    q_t < 0: LongPremium  (long BTCUSDC, short BTCUSDT)
- Expected gross directional return over holding horizon H_t (in bps):
    mu_edge(t) = [dislocation_t * (1 - phi_t^{H_t}) + w_carry * (H_t / B_8h) * (F_USDC - F_USDT)] * 1e4
  where phi_t is the causal rolling AR(1) persistence (strictly gated on phi > 0
  so negative autocorrelation / bid-ask bounce is never misclassified as OU
  reversion), and (F_USDC - F_USDT) is the latest realized 8h funding carry.
- Optional non-parametric cross-check uses exact Pool-Adjacent-Violators (PAVA)
  isotonic regression on strictly matured historical trades with hard
  min_history enforcement (replacing biased np.maximum.accumulate).
- Transaction-cost-aware Garleanu-Pedersen / Davis-Norman hysteresis deadband
  separates {Enter, Hold, Flat, Risk-Off}, eliminating the legacy Widen
  0.95 <-> 0.25 position sawtooth and matching round-trip cost accounting 1:1
  with src/backtest.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.decomposition import infer_bar_minutes


@dataclass(frozen=True)
class StrategyConfig:
    ou_window_hours: float = 168.0
    ou_min_obs: int = 60
    ou_phi_min: float = 0.05
    ou_phi_max: float = 0.9985
    horizon_min_minutes: float = 60.0
    horizon_max_minutes: float = 4320.0
    horizon_default_minutes: float = 2880.0
    fx_reversion_weight: float = 1.0
    carry_weight: float = 1.0
    use_pava_edge: bool = False
    pava_min_history: int = 120
    pava_bins: int = 10
    pava_refit_bars: int = 24
    entry_cost_multiplier: float = 1.15
    exit_edge_buffer_bps: float = 0.0
    edge_buffer_bps: float = 0.50
    risk_aversion_gamma: float = 1.0
    rebalance_deadband: float = 0.35
    min_trade_size: float = 0.15
    stress_entry_multiplier: float = 1.75
    stress_max_size: float = 0.50
    self_exciting_max_size: float = 0.50
    use_regime_gate: bool = True
    use_depeg_gate: bool = True
    use_self_exciting_gate: bool = False
    max_holding_hours: float = 120.0


@dataclass(frozen=True)
class CalibratedEdgeConfig:
    """Weights and thresholds of the calibrated-edge rule, chosen on March 2024 to February 2025."""

    fx_weight: float = 0.5
    basis_weight: float = 1.0
    funding_weight: float = 2.0
    smooth_halflife_minutes: float = 30.0
    entry_cost_multiple: float = 1.0
    exit_edge_bps: float = -1.5


def pava_isotonic_increasing(y: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Exact Pool-Adjacent-Violators Algorithm (PAVA) for non-decreasing isotonic regression."""
    y_arr = np.asarray(y, dtype=np.float64)
    n = y_arr.size
    if n <= 1:
        return y_arr.copy()
    w_arr = np.ones(n, dtype=np.float64) if weights is None else np.maximum(np.asarray(weights, dtype=np.float64), 1e-12)

    # Stack of pooled blocks: [weighted_sum, total_weight, start_idx, end_idx]
    blocks: list[list[float]] = []
    for i in range(n):
        blocks.append([y_arr[i] * w_arr[i], w_arr[i], float(i), float(i)])
        while len(blocks) >= 2:
            b_prev = blocks[-2]
            b_curr = blocks[-1]
            if (b_prev[0] / b_prev[1]) > (b_curr[0] / b_curr[1]):
                b_prev[0] += b_curr[0]
                b_prev[1] += b_curr[1]
                b_prev[3] = b_curr[3]
                blocks.pop()
            else:
                break

    out = np.empty(n, dtype=np.float64)
    for wsum, wtot, start, end in blocks:
        out[int(start) : int(end) + 1] = wsum / wtot
    return out


def fit_pava_edge_curve(
    abs_signal_bps: np.ndarray,
    realized_edge_bps: np.ndarray,
    *,
    n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit causal non-decreasing isotonic expected-edge curve via quantile binning + PAVA."""
    valid = np.isfinite(abs_signal_bps) & np.isfinite(realized_edge_bps)
    x = abs_signal_bps[valid]
    y = realized_edge_bps[valid]
    if x.size < 2:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    bins = max(2, min(int(n_bins), x.size // 5))
    edges = np.unique(np.quantile(x, np.linspace(0.0, 1.0, bins + 1)))
    if edges.size < 2:
        return np.array([float(np.median(x))], dtype=np.float64), np.array([float(np.mean(y))], dtype=np.float64)

    idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, edges.size - 2)
    x_bins: list[float] = []
    y_bins: list[float] = []
    w_bins: list[float] = []
    for b in range(edges.size - 1):
        mask = idx == b
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        x_bins.append(float(np.median(x[mask])))
        # Use trimmed / mean edge per bin (unbiased estimator, unlike running max)
        y_bins.append(float(np.mean(y[mask])))
        w_bins.append(float(cnt))

    if not x_bins:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    x_arr = np.asarray(x_bins, dtype=np.float64)
    y_arr = np.asarray(y_bins, dtype=np.float64)
    w_arr = np.asarray(w_bins, dtype=np.float64)
    order = np.argsort(x_arr)
    x_arr = x_arr[order]
    y_iso = pava_isotonic_increasing(y_arr[order], w_arr[order])
    return x_arr, y_iso


def estimate_causal_ou_params(
    dislocation: pd.Series,
    *,
    bar_minutes: float,
    cfg: StrategyConfig,
) -> pd.DataFrame:
    """Vectorized strictly causal rolling AR(1)/OU persistence phi_t and half-life H_t.

    Never applies abs(rho): negative autocorrelation (bid-ask bounce) yields
    phi = NaN / reversion_fraction = 0 so noise bounce is not chased.
    """
    x = pd.to_numeric(dislocation, errors="coerce").astype(np.float64)
    x_lag = x.shift(1)

    win_bars = max(20, round((cfg.ou_window_hours * 60.0) / max(bar_minutes, 1e-6)))
    min_obs = min(win_bars, max(15, int(cfg.ou_min_obs)))

    # Centered rolling covariance and variance shifted by 1 bar for strict causality
    m_x = x.rolling(win_bars, min_periods=min_obs).mean().shift(1)
    m_l = x_lag.rolling(win_bars, min_periods=min_obs).mean().shift(1)
    m_xl = (x * x_lag).rolling(win_bars, min_periods=min_obs).mean().shift(1)
    m_ll = (x_lag * x_lag).rolling(win_bars, min_periods=min_obs).mean().shift(1)

    cov = m_xl - (m_x * m_l)
    var = m_ll - (m_l * m_l)
    phi_raw = pd.Series(np.nan, index=x.index, dtype="float64", name="ou_phi_raw")
    valid_var = var.gt(1e-18) & cov.notna()
    phi_raw.loc[valid_var] = cov.loc[valid_var] / var.loc[valid_var]

    h_min = max(1, round(cfg.horizon_min_minutes / max(bar_minutes, 1e-6)))
    h_max = max(h_min, round(cfg.horizon_max_minutes / max(bar_minutes, 1e-6)))
    h_def = int(np.clip(round(cfg.horizon_default_minutes / max(bar_minutes, 1e-6)), h_min, h_max))

    phi_arr = phi_raw.to_numpy(dtype=np.float64)
    cases = [
        # Warmup prior: 2 half-lives = 75% expected convergence over default horizon
        ~np.isfinite(phi_arr),
        # Negative or near-zero autocorrelation: pure high-frequency bounce, not OU mean reversion
        phi_arr <= max(cfg.ou_phi_min, 0.0),
        # Near unit-root drift: little of the gap closes even over the longest horizon
        phi_arr >= cfg.ou_phi_max,
    ]
    phi_ou = np.where(np.logical_or.reduce(cases), 0.5, phi_arr)

    # Target horizon = 2 * OU half-life (captures ~75% convergence to parity/equilibrium)
    half_life = math.log(2.0) / -np.log(phi_ou)
    h_ou = np.clip(np.rint(2.0 * half_life), h_min, h_max)
    # np.float_power rounds like the scalar ** operator. np.power may not.
    rev_ou = np.clip(1.0 - np.float_power(phi_ou, h_ou), 0.0, 0.90)
    rev_unit_root = np.clip(1.0 - np.float_power(np.clip(phi_arr, 0.0, 1.0), h_max), 0.0, 0.90)

    return pd.DataFrame(
        {
            "ou_phi": phi_raw,
            "horizon_bars": np.select(cases, [h_def, h_min, h_max], default=h_ou).astype(np.int64),
            "reversion_fraction": np.select(cases, [0.75, 0.0, rev_unit_root], default=rev_ou),
        },
        index=x.index,
    )


def _ou_horizon_sigma_bps(phi: np.ndarray, horizon_bars: np.ndarray, vol_bps: np.ndarray) -> np.ndarray:
    """Exact stationary OU conditional std (bps) over horizon H:

      sigma_H = sigma_1 * sqrt((1 - phi^{2H}) / (1 - phi^2))

    Bounded by stationary variance (fixes random-walk sqrt(H) over-scaling bug!).
    """
    h = np.maximum(horizon_bars, 1.0)
    mean_reverting = (phi > 0.05) & (phi < 0.998)
    phi_ou = np.where(mean_reverting, phi, 0.5)
    ou_var_mult = (1.0 - np.float_power(phi_ou, 2.0 * h)) / np.maximum(1.0 - phi_ou * phi_ou, 1e-4)
    ou_std_mult = np.where(mean_reverting, np.sqrt(np.maximum(ou_var_mult, 1.0)), np.minimum(np.sqrt(h), 6.0))
    return np.maximum(np.minimum(ou_std_mult, 8.0) * np.maximum(vol_bps, 0.5), 2.0)


def _compute_causal_pava_edge_bps(
    dislocation: pd.Series,
    basis_raw: pd.Series,
    horizon_bars: pd.Series,
    *,
    cfg: StrategyConfig,
) -> pd.Series:
    """Causal PAVA isotonic expected reversion edge (in bps) with strict min_history."""
    m = pd.to_numeric(dislocation, errors="coerce").to_numpy(dtype=np.float64)
    p = pd.to_numeric(basis_raw, errors="coerce").to_numpy(dtype=np.float64)
    h = pd.to_numeric(horizon_bars, errors="coerce").fillna(12).astype(np.int64).to_numpy()
    abs_m_bps = np.abs(m) * 1e4
    n = m.size

    realized = np.full(n, np.nan, dtype=np.float64)
    matured_at: dict[int, list[int]] = {}
    for i in range(n):
        hi = max(1, int(h[i]))
        j = i + hi
        mat = j + 1  # strictly causal: only visible after bar j closes
        if mat < n and np.isfinite(m[i]) and np.isfinite(p[i]) and np.isfinite(p[j]) and m[i] != 0.0:
            realized[i] = float(np.sign(m[i]) * (p[i] - p[j]) * 1e4)
            matured_at.setdefault(mat, []).append(i)

    out = np.zeros(n, dtype=np.float64)
    matured: list[int] = []
    min_hist = max(20, int(cfg.pava_min_history))
    refit_step = max(1, int(cfg.pava_refit_bars))
    x_curve = np.array([], dtype=np.float64)
    y_curve = np.array([], dtype=np.float64)
    last_fit = -refit_step

    for t in range(n):
        if t in matured_at:
            matured.extend(matured_at[t])
        if len(matured) < min_hist:
            # Strictly enforce min_history: zero predicted edge until sufficient matured history
            out[t] = 0.0
            continue
        if (t - last_fit) >= refit_step or x_curve.size == 0:
            idx_arr = np.asarray(matured, dtype=np.int64)
            x_curve, y_curve = fit_pava_edge_curve(abs_m_bps[idx_arr], realized[idx_arr], n_bins=cfg.pava_bins)
            last_fit = t
        if x_curve.size > 0 and np.isfinite(abs_m_bps[t]) and np.isfinite(m[t]) and m[t] != 0.0:
            mag = float(np.interp(abs_m_bps[t], x_curve, y_curve, left=y_curve[0], right=y_curve[-1]))
            out[t] = float(np.sign(m[t]) * mag)
    return pd.Series(out, index=dislocation.index, dtype="float64", name="pava_edge_bps")


def build_strategy_signals(
    decomp: pd.DataFrame,
    regimes: pd.DataFrame,
    *,
    one_way_cost_bps: pd.Series,
    funding_diff_8h: pd.Series | None = None,
    bar_freq: str | None = None,
    cfg: StrategyConfig | None = None,
    signal_series: pd.Series | None = None,
    ou_basis: pd.DataFrame | None = None,
    ou_fx: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Generate strictly causal target positions and actions via hysteresis control.

    Parameters
    ----------
    decomp           : output of src.decomposition.decompose_premium
    regimes          : output of src.regimes.build_regime_frame
    one_way_cost_bps : exact per-bar one-way portfolio cost (bps), matching backtest 1:1
    funding_diff_8h  : optional causal latest known 8h funding diff (F_USDC - F_USDT)
                       (or 4-leg net funding diff for Track B)
    bar_freq         : bar frequency string (e.g. '5min', '1min')
    cfg              : StrategyConfig
    signal_series    : optional override for mispricing signal (defaults to decomp['basis_smooth'],
                       combined with depeg-gated fx_reversion_weight * decomp['fx_hat'] reversion)
    ou_basis         : optional estimate_causal_ou_params output for the mispricing signal
    ou_fx            : optional estimate_causal_ou_params output for decomp['fx_hat']

    The OU estimates depend only on their input series and the ou_* and horizon_* settings, so a
    sweep over other settings can compute them once and pass them in.
    """
    cfg = cfg or StrategyConfig()
    idx = decomp.index
    bar_minutes = infer_bar_minutes(idx, bar_freq=bar_freq)
    bars_per_8h = max(1.0, (8.0 * 60.0) / max(bar_minutes, 1e-6))

    disloc = (
        pd.to_numeric(signal_series.reindex(idx), errors="coerce")
        if signal_series is not None
        else pd.to_numeric(decomp["basis_smooth"], errors="coerce")
    ).rename("signal_mispricing")
    basis_vol_bps = pd.to_numeric(decomp["basis_vol"], errors="coerce").fillna(1e-4).to_numpy(dtype=np.float64) * 1e4

    # Causal OU dynamics for idiosyncratic basis component
    ou_df = ou_basis if ou_basis is not None else estimate_causal_ou_params(disloc, bar_minutes=bar_minutes, cfg=cfg)
    h_bars = ou_df["horizon_bars"].to_numpy(dtype=np.int64)
    rev_frac = ou_df["reversion_fraction"].to_numpy(dtype=np.float64)

    # Expected reversion edge from idiosyncratic basis (in bps, positive = ShortPremium q > 0)
    if cfg.use_pava_edge:
        basis_rev_bps = _compute_causal_pava_edge_bps(
            disloc,
            decomp["basis_raw"],
            ou_df["horizon_bars"],
            cfg=cfg,
        ).to_numpy(dtype=np.float64)
    else:
        basis_rev_bps = disloc.to_numpy(dtype=np.float64) * rev_frac * 1e4

    # Regime flags
    depeg_arr = regimes["depeg_flag"].reindex(idx).fillna(False).astype(bool).to_numpy()
    stress_arr = regimes["stress_flag"].reindex(idx).fillna(False).astype(bool).to_numpy()
    se_widen_arr = regimes.get("self_exciting_widen", pd.Series(False, index=idx)).reindex(idx).fillna(False).astype(bool).to_numpy()
    se_riskoff_arr = regimes.get("self_exciting_riskoff", pd.Series(False, index=idx)).reindex(idx).fillna(False).astype(bool).to_numpy()

    # Stablecoin FX peg reversion component: strictly zeroed on Layer 1 depeg_flag
    # (never force-zeroed on brief non-depeg Layer 2 volatility spikes, which only gate NEW entries!).
    fx_w = float(cfg.fx_reversion_weight) if signal_series is None else 0.0
    if fx_w > 0.0 and "fx_hat" in decomp.columns:
        fx_hat_ser = pd.to_numeric(decomp["fx_hat"], errors="coerce")
        if ou_fx is None:
            ou_fx = estimate_causal_ou_params(fx_hat_ser, bar_minutes=bar_minutes, cfg=cfg)
        fx_h = ou_fx["horizon_bars"].to_numpy(dtype=np.int64)
        fx_rev_frac = ou_fx["reversion_fraction"].to_numpy(dtype=np.float64)
        fx_phi_arr = ou_fx["ou_phi"].to_numpy(dtype=np.float64)
        no_depeg_mask = ~(cfg.use_depeg_gate and depeg_arr) if isinstance(depeg_arr, bool) else (~depeg_arr if cfg.use_depeg_gate else np.ones(len(idx), dtype=bool))
        fx_rev_bps = np.where(no_depeg_mask, fx_hat_ser.to_numpy(dtype=np.float64) * fx_rev_frac * 1e4, 0.0)
        eff_h_bars = np.where(no_depeg_mask, np.maximum(h_bars, fx_h), h_bars)
    else:
        fx_rev_bps = np.zeros(len(idx), dtype=np.float64)
        fx_phi_arr = np.full(len(idx), np.nan, dtype=np.float64)
        eff_h_bars = h_bars

    basis_phi_arr = ou_df["ou_phi"].to_numpy(dtype=np.float64)
    rev_edge_bps = basis_rev_bps + fx_w * fx_rev_bps

    # Real 8h funding-rate differential carry (strictly causal latest known rate)
    if funding_diff_8h is not None:
        f_diff = pd.to_numeric(funding_diff_8h.reindex(idx), errors="coerce").ffill().fillna(0.0).to_numpy(dtype=np.float64)
    else:
        f_diff = np.zeros(len(idx), dtype=np.float64)
    carry_edge_bps = (eff_h_bars / bars_per_8h) * f_diff * 1e4

    expected_edge_bps = rev_edge_bps + float(cfg.carry_weight) * carry_edge_bps

    # Unified cost series (exact 1:1 round-trip = 2 * one_way_cost_bps; strictly causal)
    c1_bps = pd.to_numeric(one_way_cost_bps.reindex(idx), errors="coerce").ffill().fillna(2.5).to_numpy(dtype=np.float64)
    c1_bps = np.maximum(c1_bps, 0.0)
    crt_bps = 2.0 * c1_bps

    max_hold_bars = max(1, round((cfg.max_holding_hours * 60.0) / max(bar_minutes, 1e-6)))
    gamma = max(float(cfg.risk_aversion_gamma), 0.1)
    deadband = float(np.clip(cfg.rebalance_deadband, 0.0, 1.0))
    min_size = float(np.clip(cfg.min_trade_size, 0.0, 1.0))

    n = len(idx)
    off = np.zeros(n, dtype=bool)
    stress = stress_arr if cfg.use_regime_gate else off
    se_widen = se_widen_arr if cfg.use_self_exciting_gate else off
    riskoff = (depeg_arr if cfg.use_depeg_gate else off) | (se_riskoff_arr if cfg.use_self_exciting_gate else off)

    # Regime-adjusted entry hurdle and size cap (applies to NEW entries / scale-ups;
    # does NOT panic-liquidate existing non-depeg trades during brief vol spikes!)
    size_cap = np.minimum(
        np.where(stress, np.clip(cfg.stress_max_size, 0.0, 1.0), 1.0),
        np.where(se_widen, np.clip(cfg.self_exciting_max_size, 0.0, 1.0), 1.0),
    )
    stress_mult = float(cfg.stress_entry_multiplier)
    hurdle_mult = float(cfg.entry_cost_multiplier) * np.where(stress, stress_mult, 1.0) * np.where(se_widen, stress_mult, 1.0)
    entry_hurdle_bps = hurdle_mult * crt_bps + float(cfg.edge_buffer_bps)

    edge_bps = np.where(np.isfinite(expected_edge_bps), expected_edge_bps, 0.0)
    phi_eff = np.where(np.isfinite(fx_phi_arr), fx_phi_arr, basis_phi_arr)
    sigma_h_bps = _ou_horizon_sigma_bps(phi_eff, eff_h_bars, basis_vol_bps)
    unconstrained_target = np.clip(edge_bps / (gamma * sigma_h_bps), -size_cap, size_cap)

    # A flat account enters only if directional edge clears full round-trip hurdle + buffer
    can_enter = (np.abs(edge_bps) > entry_hurdle_bps) & (np.abs(unconstrained_target) >= min_size)
    can_scale_up = ~(stress | se_widen)
    exit_edge_bps = -float(cfg.exit_edge_buffer_bps)

    target_pos = [0.0] * n
    action = ["Flat"] * n
    curr_pos = 0.0
    hold_bars = 0

    bars = zip(
        riskoff.tolist(),
        can_enter.tolist(),
        can_scale_up.tolist(),
        edge_bps.tolist(),
        entry_hurdle_bps.tolist(),
        unconstrained_target.tolist(),
        strict=True,
    )
    for t, (riskoff_t, can_enter_t, can_scale_up_t, edge_t, hurdle_t, q_star) in enumerate(bars):
        if riskoff_t:
            curr_pos = 0.0
            action[t] = "Risk-Off"
        elif curr_pos == 0.0:
            if can_enter_t:
                curr_pos = q_star
                hold_bars = 1
                action[t] = "Enter"
        else:
            side = 1.0 if curr_pos > 0.0 else -1.0
            aligned_edge = side * edge_t

            # A position that would be opened again at once starts a new holding period instead of
            # paying a round trip to come back
            if hold_bars >= max_hold_bars and can_enter_t and aligned_edge > 0.0:
                hold_bars = 0

            # Exit on time stop or full convergence / sign reversal of expected edge
            if hold_bars >= max_hold_bars or aligned_edge <= exit_edge_bps:
                curr_pos = 0.0
            else:
                # Transaction-cost-optimal hysteresis (Davis-Norman no-trade band):
                # Hold position size constant during convergence (avoiding costly
                # mid-trade scale-down/scale-up churn). Only scale UP in calm regimes
                # if target jump exceeds deadband AND aligned edge clears full RT cost.
                if (
                    can_scale_up_t
                    and side * q_star > 0.0
                    and abs(q_star) - abs(curr_pos) >= deadband
                    and aligned_edge > hurdle_t
                ):
                    curr_pos = q_star
                hold_bars += 1
                action[t] = "Hold"

        target_pos[t] = curr_pos

    return pd.DataFrame(
        {
            "signal_mispricing": disloc,
            "ou_phi": ou_df["ou_phi"],
            "horizon_bars": ou_df["horizon_bars"],
            "reversion_fraction": ou_df["reversion_fraction"],
            "rev_edge_bps": rev_edge_bps,
            "carry_edge_bps": carry_edge_bps,
            "expected_edge_bps": expected_edge_bps,
            "one_way_cost_bps": c1_bps,
            "round_trip_cost_bps": crt_bps,
            "entry_hurdle_bps": entry_hurdle_bps,
            "unconstrained_target": unconstrained_target,
            "target_position": np.array(target_pos, dtype=np.float64),
            "action": np.array(action, dtype=object),
        },
        index=idx,
    )


def build_calibrated_edge_signals(
    decomp: pd.DataFrame,
    regimes: pd.DataFrame,
    *,
    one_way_cost_bps: pd.Series,
    funding_diff_8h: pd.Series | None = None,
    bar_freq: str | None = None,
    cfg: CalibratedEdgeConfig | None = None,
) -> pd.DataFrame:
    """Trade full size when a fixed-weight forecast of the pair's gain exceeds its round-trip cost.

        edge = fx_weight * EWMA(fx) + basis_weight * EWMA(p_raw - fx) + funding_weight * funding_diff

    The weights say how much of each part a position earns over about three days: half of a
    stablecoin deviation reverts, nearly all of the perpetual basis does, and the latest funding
    differential persists for about two settlements. The position closes once the edge has crossed
    zero by ``-exit_edge_bps``, and it stays flat while the depeg gate is on.
    """
    cfg = cfg or CalibratedEdgeConfig()
    idx = decomp.index
    halflife = max(1.0, cfg.smooth_halflife_minutes / infer_bar_minutes(idx, bar_freq=bar_freq))

    # Spot USDCUSDT when available, otherwise the median spread of the other pairs
    fx = decomp["fx_spot"].combine_first(decomp["fx_xsec"]).ffill()
    fx_bps = (fx * 1e4).ewm(halflife=halflife, adjust=False).mean()
    basis_bps = ((decomp["p_raw"] - fx) * 1e4).ewm(halflife=halflife, adjust=False).mean()
    funding_bps = funding_diff_8h.reindex(idx).ffill().fillna(0.0) * 1e4 if funding_diff_8h is not None else 0.0
    edge_bps = cfg.fx_weight * fx_bps + cfg.basis_weight * basis_bps + cfg.funding_weight * funding_bps
    hurdle_bps = cfg.entry_cost_multiple * 2.0 * one_way_cost_bps.reindex(idx)
    depeg = regimes["depeg_flag"].reindex(idx).fillna(False).astype(bool)

    target_pos: list[float] = []
    action: list[str] = []
    curr = 0.0
    for depeg_t, edge_t, hurdle_t in zip(depeg.tolist(), edge_bps.tolist(), hurdle_bps.tolist(), strict=True):
        act = "Hold" if curr != 0.0 else "Flat"
        if depeg_t:
            curr, act = 0.0, "Risk-Off"
        elif curr == 0.0:
            # A missing edge or hurdle compares false, so the account stays flat
            if abs(edge_t) > hurdle_t:
                curr, act = math.copysign(1.0, edge_t), "Enter"
        elif curr * edge_t <= cfg.exit_edge_bps:
            curr, act = 0.0, "Flat"
        target_pos.append(curr)
        action.append(act)

    return pd.DataFrame(
        {
            "expected_edge_bps": edge_bps,
            "entry_hurdle_bps": hurdle_bps,
            "target_position": np.array(target_pos, dtype=np.float64),
            "action": np.array(action, dtype=object),
        },
        index=idx,
    )


def build_naive_signals(
    p_raw: pd.Series,
    *,
    entry_bps: float = 10.0,
    exit_bps: float = 0.0,
    depeg_flag: pd.Series | None = None,
) -> pd.DataFrame:
    """Simple stateful fixed-threshold mean-reversion benchmark on p_raw.

    If ``depeg_flag`` is provided, immediately flattens to Risk-Off on depeg
    (used for the +depeg_gate ablation step).
    """
    p_bps = pd.to_numeric(p_raw, errors="coerce").to_numpy(dtype=np.float64) * 1e4
    depeg = (
        depeg_flag.reindex(p_raw.index).fillna(False).astype(bool).to_numpy()
        if depeg_flag is not None
        else np.zeros(p_bps.size, dtype=bool)
    )
    entry = abs(float(entry_bps))
    exit_thr = float(exit_bps)

    n = p_bps.size
    pos = [0.0] * n
    action = ["Flat"] * n
    curr = 0.0

    for t, (val, depeg_t) in enumerate(zip(p_bps.tolist(), depeg.tolist(), strict=True)):
        if depeg_t:
            curr = 0.0
            action[t] = "Risk-Off"
            continue

        if not math.isfinite(val):
            pos[t] = curr
            action[t] = "Hold" if curr != 0.0 else "Flat"
            continue

        if curr == 0.0:
            if val > entry:
                curr = 1.0  # ShortPremium
                action[t] = "Enter"
            elif val < -entry:
                curr = -1.0  # LongPremium
                action[t] = "Enter"
        else:
            if (curr > 0.0 and val <= exit_thr) or (curr < 0.0 and val >= -exit_thr):
                curr = 0.0
            else:
                action[t] = "Hold"
        pos[t] = curr

    return pd.DataFrame(
        {"target_position": np.array(pos, dtype=np.float64), "action": np.array(action, dtype=object)},
        index=p_raw.index,
    )
