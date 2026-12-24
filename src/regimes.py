"""Strictly causal 3-layer regime detection and self-excitation engine.

Replaces pseudo-physics proxies and expanding-quantile thresholds with three
calibrated, unit-invariant, prefix-invariant layers:

1. Layer 1 — Zero-Lag Cross-Asset FX Depeg Gate:
   Physical basis-point circuit breaker on unsmoothed cross-asset FX proxy
   (and spot USDCUSDT when available) with immediate severe-shock trigger and
   hysteresis cooldown on recovery.
2. Layer 2 — Causal Volatility-Ratio, Two-Sided CUSUM & 2-State Markov Filter:
   - Fast/slow EWMA volatility ratio (scale-invariant, ~1.0 in calm markets)
   - Two-sided Page-Hinkley / variance-shift & mean-shift CUSUM on Kalman z_t
   - Online Hamilton (1989) 2-state Gaussian-variance Markov filter returning
     calibrated posterior stress probability in [0, 1]
3. Layer 3 — Self-Exciting Shock Clustering (Two Properly Specified Models):
   - Discrete-time INGARCH(1,1) / Bernoulli-Hawkes intensity model on bar grid
     with exact discrete likelihood, analytic gradient, and persistence ratio
     n = alpha / (1 - beta) in [0, 1).
   - Fixed continuous-time exponential Hawkes MLE in **bar units** with
     dimensionless branching ratio n = (1 - eps) * sigmoid(theta_n) in (0, 1-eps)
     and exact Ogata (1978) analytic gradient — zero look-ahead and left-continuous
     predictable intensity lambda(t^-).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter

from src.decomposition import infer_bar_minutes


@dataclass(frozen=True)
class RegimeConfig:
    # Layer 1: Zero-lag physical stablecoin depeg circuit breaker
    depeg_delta_bps: float = 50.0
    depeg_severe_bps: float = 100.0
    depeg_min_minutes: float = 10.0
    depeg_recover_bps: float = 25.0
    depeg_cooldown_minutes: float = 60.0
    # Layer 2: Causal vol-ratio + CUSUM + 2-state Markov filter
    vol_fast_halflife_hours: float = 0.5
    vol_slow_halflife_hours: float = 12.0
    vol_ratio_enter: float = 2.25
    vol_ratio_exit: float = 1.50
    cusum_var_k: float = 0.50
    cusum_var_h: float = 18.0
    cusum_mean_k: float = 0.50
    cusum_mean_h: float = 12.0
    markov_p00: float = 0.995
    markov_p11: float = 0.975
    markov_stress_vol_mult: float = 2.5
    markov_enter_prob: float = 0.80
    markov_exit_prob: float = 0.35
    # Layer 3: Self-exciting shock clustering
    event_z_threshold: float = 2.0
    enable_ingarch: bool = True
    ingarch_window_hours: float = 96.0
    ingarch_refit_hours: float = 12.0
    ingarch_min_events: int = 10
    ingarch_widen_n: float = 0.65
    ingarch_riskoff_n: float = 0.85
    enable_hawkes: bool = True
    hawkes_warmup_hours: float = 24.0
    hawkes_window_hours: float = 72.0
    hawkes_refit_hours: float = 8.0
    hawkes_min_events: int = 8
    hawkes_stability_epsilon: float = 0.02
    hawkes_widen_n: float = 0.65
    hawkes_riskoff_n: float = 0.85


@dataclass(frozen=True)
class HawkesBarParams:
    mu: float
    alpha: float
    beta: float

    @property
    def branching_ratio(self) -> float:
        return self.alpha / self.beta if self.beta > 0 else 0.0


@dataclass(frozen=True)
class IngarchParams:
    omega: float
    alpha: float
    beta: float

    @property
    def branching_ratio(self) -> float:
        denom = max(1.0 - self.beta, 1e-6)
        return float(np.clip(self.alpha / denom, 0.0, 0.999))


# ---------------------------------------------------------------------------
# Layer 1: Zero-lag cross-asset stablecoin depeg gate
# ---------------------------------------------------------------------------

def detect_depeg_gate(
    fx_xsec: pd.Series,
    *,
    fx_spot: pd.Series | None = None,
    onchain_depeg_flag: pd.Series | None = None,
    bar_minutes: float = 5.0,
    depeg_delta_bps: float = 20.0,
    depeg_severe_bps: float = 50.0,
    depeg_min_minutes: float = 5.0,
    depeg_recover_bps: float = 10.0,
    depeg_cooldown_minutes: float = 30.0,
) -> pd.DataFrame:
    """Strictly causal physical stablecoin depeg circuit breaker with cooldown."""
    abs_xsec_bps = pd.to_numeric(fx_xsec, errors="coerce").abs().to_numpy(dtype=np.float64) * 1e4
    if fx_spot is not None:
        abs_spot_bps = pd.to_numeric(fx_spot.reindex(fx_xsec.index), errors="coerce").abs().to_numpy(dtype=np.float64) * 1e4
        # Use max(cross-asset, spot) when spot is available so either sensor trips safety
        fx_dev_bps = np.fmax(abs_xsec_bps, abs_spot_bps)
    else:
        fx_dev_bps = abs_xsec_bps

    if onchain_depeg_flag is not None:
        onchain_arr = onchain_depeg_flag.reindex(fx_xsec.index).fillna(False).astype(bool).to_numpy()
    else:
        onchain_arr = np.zeros(len(fx_dev_bps), dtype=bool)

    min_bars = max(1, math.ceil(float(depeg_min_minutes) / max(bar_minutes, 1e-6)))
    cooldown_bars = max(1, math.ceil(float(depeg_cooldown_minutes) / max(bar_minutes, 1e-6)))
    delta_bps = abs(float(depeg_delta_bps))
    severe_bps = max(delta_bps, abs(float(depeg_severe_bps)))
    recover_bps = min(delta_bps, abs(float(depeg_recover_bps)))

    n = fx_dev_bps.shape[0]
    depeg_active = np.zeros(n, dtype=bool)
    depeg_reason = np.full(n, "none", dtype=object)

    consec_breach = 0
    consec_recover = 0
    in_depeg = False

    for t, (dev, oc) in enumerate(zip(fx_dev_bps.tolist(), onchain_arr.tolist(), strict=True)):
        finite = math.isfinite(dev)

        if finite and dev >= delta_bps:
            consec_breach += 1
        else:
            consec_breach = 0

        if not in_depeg:
            if oc:
                in_depeg = True
                consec_recover = 0
                depeg_reason[t] = "onchain_depeg"
            elif finite and dev >= severe_bps:
                in_depeg = True
                consec_recover = 0
                depeg_reason[t] = "severe_fx_shock"
            elif consec_breach >= min_bars:
                in_depeg = True
                consec_recover = 0
                depeg_reason[t] = "sustained_fx_depeg"
        else:
            if (not oc) and finite and (dev <= recover_bps):
                consec_recover += 1
                if consec_recover >= cooldown_bars:
                    in_depeg = False
                    consec_recover = 0
            else:
                consec_recover = 0
            if in_depeg:
                depeg_reason[t] = "onchain_depeg" if oc else "depeg_cooldown_active"

        depeg_active[t] = in_depeg

    return pd.DataFrame(
        {
            "fx_dev_bps": fx_dev_bps,
            "depeg_flag": depeg_active,
            "depeg_reason": depeg_reason,
        },
        index=fx_xsec.index,
    )


# ---------------------------------------------------------------------------
# Layer 2: Causal Vol-Ratio + Two-Sided CUSUM + 2-State Markov Filter
# ---------------------------------------------------------------------------

def _causal_cusum(z_values: np.ndarray, *, k_var: float, k_mean: float) -> tuple[np.ndarray, np.ndarray]:
    """Two-sided mean-shift CUSUM and upper variance-shift CUSUM on standardized z_t."""
    c_var: list[float] = []
    c_mean: list[float] = []
    s_pos = 0.0
    s_neg = 0.0
    s_var = 0.0

    observed = np.isfinite(z_values).tolist()
    for zc, seen in zip(np.clip(z_values, -5.0, 5.0).tolist(), observed, strict=True):
        if seen:
            s_var = max(0.0, s_var + (zc * zc - 1.0) - k_var)
            s_pos = max(0.0, s_pos + zc - k_mean)
            s_neg = max(0.0, s_neg - zc - k_mean)
        c_var.append(s_var)
        c_mean.append(max(s_pos, s_neg))
    return np.array(c_var, dtype=np.float64), np.array(c_mean, dtype=np.float64)


def _gaussian_loglik(z: np.ndarray, variance: float) -> np.ndarray:
    """Log density of N(0, variance) at z clipped to [-6, 6], and 0 where z is missing."""
    zc = np.clip(z, -6.0, 6.0)
    log_norm = -0.5 * math.log(2.0 * math.pi * variance)
    return np.where(np.isfinite(z), log_norm - 0.5 * (zc * zc) / variance, 0.0)


def _online_markov_stress_filter(
    z_basis: np.ndarray,
    z_fx: np.ndarray,
    *,
    p00: float = 0.995,
    p11: float = 0.975,
    stress_vol_mult: float = 2.5,
) -> np.ndarray:
    """Online Hamilton (1989) 2-state Gaussian-variance filter (strictly causal).

    State 0 (calm):   z ~ N(0, 1)
    State 1 (stress): z ~ N(0, stress_vol_mult^2)
    """
    p00_c = float(np.clip(p00, 0.5, 0.9999))
    p11_c = float(np.clip(p11, 0.5, 0.9999))
    p01 = 1.0 - p00_c
    p10 = 1.0 - p11_c

    # Stationary prior
    pi1 = p01 / max(p01 + p10, 1e-12)
    pi0 = 1.0 - pi1

    s1_sq = max(float(stress_vol_mult), 1.2) ** 2
    ll_calm = _gaussian_loglik(z_basis, 1.0) + _gaussian_loglik(z_fx, 1.0)
    ll_stress = _gaussian_loglik(z_basis, s1_sq) + _gaussian_loglik(z_fx, s1_sq)

    out: list[float] = []
    for ll0, ll1 in zip(ll_calm.tolist(), ll_stress.tolist(), strict=True):
        # Prediction step
        pred0 = pi0 * p00_c + pi1 * p10
        pred1 = pi0 * p01 + pi1 * p11_c

        # Log-sum-exp stabilized Bayes update
        a0 = math.log(max(pred0, 1e-15)) + ll0
        a1 = math.log(max(pred1, 1e-15)) + ll1
        m = max(a0, a1)
        w0 = math.exp(a0 - m)
        w1 = math.exp(a1 - m)
        denom = w0 + w1
        pi0 = w0 / denom
        pi1 = w1 / denom
        out.append(pi1)

    return np.array(out, dtype=np.float64)


# ---------------------------------------------------------------------------
# Layer 3A: Fixed Dimensionless Exponential Hawkes MLE in Bar Units
# ---------------------------------------------------------------------------

def _hawkes_nll_and_grad(
    theta: np.ndarray,
    event_times: np.ndarray,
    horizon: float,
    stability_epsilon: float,
) -> tuple[float, np.ndarray]:
    """Exact Ogata (1978) negative log-likelihood and analytic gradient in bar units.

    Reparameterization (dimensionless branching ratio!):
      mu    = exp(theta[0])
      beta  = exp(theta[1])                        (in bar^-1)
      n     = (1 - eps) * sigmoid(theta[2])        (strictly in (0, 1 - eps))
      alpha = n * beta                             (in bar^-1)
    """
    if event_times.size == 0 or horizon <= 0.0:
        return 1e12, np.zeros(3, dtype=np.float64)

    t0 = min(max(float(theta[0]), -18.0), 6.0)
    t1 = min(max(float(theta[1]), -8.0), 3.0)
    t2 = min(max(float(theta[2]), -12.0), 12.0)

    mu = math.exp(t0)
    beta = math.exp(t1)
    sig = 1.0 / (1.0 + math.exp(-t2))
    n_max = 1.0 - min(max(float(stability_epsilon), 1e-4), 0.5)
    n_branch = n_max * sig
    alpha = n_branch * beta

    # Single O(M) recursion for A_i = sum_{j<i} exp(-beta*(t_i - t_j))
    # and dA_i/dbeta = -B_i where B_i = sum_{j<i} (t_i - t_j)*exp(-beta*(t_i - t_j))
    loglik = 0.0
    d_ll_dmu = 0.0
    d_ll_dalpha = 0.0
    d_ll_dbeta = 0.0

    a_sum = 0.0
    b_sum = 0.0
    prev_t = 0.0

    for idx, ti in enumerate(event_times.tolist()):
        if idx > 0:
            dt = ti - prev_t
            e_dt = math.exp(-beta * dt)
            b_sum = e_dt * (b_sum + dt * a_sum)
            a_sum = e_dt * a_sum

        lam = mu + alpha * a_sum
        if lam <= 1e-18 or not math.isfinite(lam):
            return 1e12, np.zeros(3, dtype=np.float64)

        inv_lam = 1.0 / lam
        loglik += math.log(lam)
        d_ll_dmu += inv_lam
        d_ll_dalpha += a_sum * inv_lam
        d_ll_dbeta += (-alpha * b_sum) * inv_lam

        # Add event idx into sums for subsequent events
        a_sum += 1.0
        prev_t = ti

    # Compensator integral: mu*T + (alpha/beta) * sum_i (1 - exp(-beta*(T - t_i)))
    rem = horizon - event_times
    e_rem = np.exp(-beta * rem)
    one_minus_e = 1.0 - e_rem
    sum_ome = float(np.sum(one_minus_e))
    sum_rem_e = float(np.sum(rem * e_rem))

    integral = mu * horizon + n_branch * sum_ome
    nll = -(loglik - integral)
    if not math.isfinite(nll):
        return 1e12, np.zeros(3, dtype=np.float64)

    # Derivatives of integral wrt (mu, n_branch, beta)
    # Note: alpha = n_branch * beta, so:
    # dL/dt0 = mu * (d_ll_dmu - horizon)
    # dL/dt2 = dn/dt2 * (beta * d_ll_dalpha - sum_ome)
    # dL/dt1 = beta * (n_branch * d_ll_dalpha + d_ll_dbeta - n_branch * sum_rem_e)
    dn_dt2 = n_branch * (1.0 - sig)
    g0 = -(mu * (d_ll_dmu - horizon))
    g1 = -(beta * (n_branch * d_ll_dalpha + d_ll_dbeta - n_branch * sum_rem_e))
    g2 = -(dn_dt2 * (beta * d_ll_dalpha - sum_ome))

    grad = np.array([g0, g1, g2], dtype=np.float64)
    if not np.all(np.isfinite(grad)):
        return 1e12, np.zeros(3, dtype=np.float64)
    return float(nll), grad


def fit_hawkes_bar_units(
    event_times_bars: np.ndarray,
    horizon_bars: float,
    *,
    stability_epsilon: float = 0.02,
    maxiter: int = 150,
) -> HawkesBarParams | None:
    """Fit 1D exponential Hawkes process in bar units via exact analytic-gradient L-BFGS-B."""
    times = np.asarray(event_times_bars, dtype=np.float64)
    times = times[np.isfinite(times) & (times > 0.0) & (times <= horizon_bars)]
    if times.size < 3 or horizon_bars <= 1.0:
        return None
    times = np.sort(times)

    rate = times.size / horizon_bars
    inter = np.diff(times)
    pos_inter = inter[inter > 0.0]
    med_inter = float(np.median(pos_inter)) if pos_inter.size else max(1.0 / max(rate, 1e-6), 2.0)

    mu0 = max(0.5 * rate, 1e-5)
    beta0 = float(np.clip(1.0 / max(med_inter, 1.0), 0.01, 2.0))
    # Initialize branching ratio near 0.35
    x0 = np.array([math.log(mu0), math.log(beta0), -0.6], dtype=np.float64)
    bounds = [(-16.0, 4.0), (-6.0, 2.0), (-8.0, 8.0)]

    res = minimize(
        _hawkes_nll_and_grad,
        x0,
        args=(times, float(horizon_bars), float(stability_epsilon)),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": maxiter, "ftol": 1e-9},
    )
    if not res.success and not np.isfinite(res.fun):
        return None

    mu = math.exp(float(res.x[0]))
    beta = math.exp(float(res.x[1]))
    sig = 1.0 / (1.0 + math.exp(-float(res.x[2])))
    n_max = 1.0 - float(np.clip(stability_epsilon, 1e-4, 0.5))
    n_branch = n_max * sig
    alpha = n_branch * beta

    if not (math.isfinite(mu) and math.isfinite(alpha) and math.isfinite(beta) and beta > 0.0):
        return None
    if alpha / beta >= 1.0:
        return None
    return HawkesBarParams(mu=mu, alpha=alpha, beta=beta)


def estimate_hawkes_causal(
    events: pd.Series,
    *,
    bar_minutes: float = 5.0,
    warmup_hours: float = 24.0,
    window_hours: float = 24.0,
    refit_hours: float = 4.0,
    min_events: int = 10,
    stability_epsilon: float = 0.02,
) -> pd.DataFrame:
    """Strictly causal rolling Hawkes estimation in bar units (zero look-ahead).

    - Fixed warmup_bars, window_bars, min_events (no total_span or future-max peeking).
    - Predictable left-continuous intensity lambda(t^-) excludes event at bar t.
    """
    ev = events.fillna(False).astype(bool).to_numpy()
    n = ev.shape[0]
    warmup_bars = max(10, round((warmup_hours * 60.0) / max(bar_minutes, 1e-6)))
    window_bars = max(10, round((window_hours * 60.0) / max(bar_minutes, 1e-6)))
    refit_bars = max(1, round((refit_hours * 60.0) / max(bar_minutes, 1e-6)))
    min_ev = max(3, int(min_events))

    n_t = [math.nan] * n
    lam_t = [math.nan] * n
    mu_t = [math.nan] * n
    alpha_t = [math.nan] * n
    beta_t = [math.nan] * n
    fit_ok = [False] * n

    event_positions = np.flatnonzero(ev).astype(np.float64)
    params: HawkesBarParams | None = None
    last_attempt = -refit_bars
    last_fit_ok = False
    excitation = 0.0
    decay = 0.0
    branching = math.nan

    for t, event_t in enumerate(ev.tolist()):
        # Strictly predictable intensity lambda(t^-) uses events < t BEFORE updating with ev[t]
        if params is not None:
            excitation *= decay
            lam_t[t] = params.mu + params.alpha * excitation
            n_t[t] = branching
            mu_t[t] = params.mu
            alpha_t[t] = params.alpha
            beta_t[t] = params.beta
            fit_ok[t] = last_fit_ok

            # Update excitation state after bar t is observed
            if event_t:
                excitation += 1.0

        # Scheduled causal refit using events up to and including bar t
        if t >= warmup_bars and (t - last_attempt) >= refit_bars:
            last_attempt = t
            win_start = max(0, t - window_bars + 1)
            horizon = float(t - win_start + 1)
            left = int(np.searchsorted(event_positions, win_start, side="left"))
            right = int(np.searchsorted(event_positions, t, side="right"))
            win_times = event_positions[left:right] - float(win_start) + 1.0
            if win_times.size >= min_ev:
                fitted = fit_hawkes_bar_units(
                    win_times,
                    horizon,
                    stability_epsilon=stability_epsilon,
                )
                if fitted is not None:
                    params = fitted
                    last_fit_ok = True
                    decay = math.exp(-params.beta)
                    branching = params.branching_ratio
                    # Recompute exact excitation state under new beta from events <= t
                    dt = float(t) - event_positions[left:right]
                    excitation = float(np.sum(np.exp(-params.beta * dt)))
                else:
                    last_fit_ok = False
            else:
                last_fit_ok = False

    return pd.DataFrame(
        {
            "hawkes_n": np.array(n_t, dtype=np.float64),
            "hawkes_lambda": np.array(lam_t, dtype=np.float64),
            "hawkes_mu": np.array(mu_t, dtype=np.float64),
            "hawkes_alpha": np.array(alpha_t, dtype=np.float64),
            "hawkes_beta": np.array(beta_t, dtype=np.float64),
            "hawkes_fit_ok": np.array(fit_ok, dtype=bool),
        },
        index=events.index,
    )


# ---------------------------------------------------------------------------
# Layer 3B: Discrete-Time Self-Exciting INGARCH(1,1) / Discrete Hawkes
# ---------------------------------------------------------------------------

def _ingarch_nll_and_grad(theta: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Poisson/Bernoulli INGARCH(1,1) NLL with exact analytic gradient.

    Model: lambda_t = omega + alpha * y_{t-1} + beta * lambda_{t-1}
    Parameterization (guarantees omega > 0, alpha >= 0, beta >= 0, alpha + beta < 0.98):
      omega = exp(theta[0])
      p_sum = 0.98 * sigmoid(theta[1])          (total persistence alpha + beta)
      share = sigmoid(theta[2])                 (alpha / (alpha + beta))
      alpha = p_sum * share
      beta  = p_sum * (1 - share)
    """
    n = y.shape[0]
    if n < 5:
        return 1e12, np.zeros(3, dtype=np.float64)

    t0 = min(max(float(theta[0]), -14.0), 2.0)
    t1 = min(max(float(theta[1]), -10.0), 10.0)
    t2 = min(max(float(theta[2]), -10.0), 10.0)

    omega = math.exp(t0)
    s1 = 1.0 / (1.0 + math.exp(-t1))
    s2 = 1.0 / (1.0 + math.exp(-t2))
    p_sum = 0.98 * s1
    alpha = p_sum * s2
    beta = p_sum * (1.0 - s2)

    # Initialize lambda_0 at unconditional mean omega / (1 - p_sum)
    denom = max(1.0 - p_sum, 1e-4)
    lam_0 = max(omega / denom, 1e-8)
    y_prev = y[:-1]
    y_curr = y[1:]

    # lambda_t and its derivatives all follow s_t = x_t + beta * s_{t-1}, a first-order linear filter
    b_coef, a_coef = [1.0], [1.0, -beta]
    lam, _ = lfilter(b_coef, a_coef, omega + alpha * y_prev, zi=[beta * lam_0])
    if not np.all((lam > 1e-12) & np.isfinite(lam)):
        return 1e12, np.zeros(3, dtype=np.float64)
    lam_prev = np.concatenate([[lam_0], lam[:-1]])
    dlam_input = np.stack([np.ones(n - 1), y_prev, lam_prev])
    dlam_0 = np.array([[1.0], [lam_0], [lam_0]]) / denom
    dlam, _ = lfilter(b_coef, a_coef, dlam_input, zi=beta * dlam_0)  # rows: d omega, d alpha, d beta

    # Poisson QML NLL: lam - y * log(lam) (consistent for binary/count arrivals). The log term is zero
    # without an event. math.log and cumsum round exactly like a bar-by-bar sum, which matters because
    # a different rounding would send the optimizer down another path.
    nll_t = lam.copy()
    events = np.flatnonzero(y_curr)
    nll_t[events] -= y_curr[events] * [math.log(v) for v in lam[events].tolist()]
    nll = float(np.cumsum(nll_t)[-1])
    d_nll_dlam = 1.0 - y_curr / lam
    g_omega, g_alpha, g_beta = np.cumsum(d_nll_dlam * dlam, axis=1)[:, -1].tolist()

    # Chain rule to (t0, t1, t2)
    dp_dt1 = p_sum * (1.0 - s1)
    ds2_dt2 = s2 * (1.0 - s2)
    gt0 = g_omega * omega
    gt1 = (g_alpha * s2 + g_beta * (1.0 - s2)) * dp_dt1
    gt2 = (g_alpha - g_beta) * p_sum * ds2_dt2

    grad = np.array([gt0, gt1, gt2], dtype=np.float64)
    if not (math.isfinite(nll) and np.all(np.isfinite(grad))):
        return 1e12, np.zeros(3, dtype=np.float64)
    return float(nll), grad


def fit_ingarch(y_window: np.ndarray, *, maxiter: int = 100) -> IngarchParams | None:
    """Fit discrete-time INGARCH(1,1) self-exciting model via analytic-gradient L-BFGS-B."""
    y = np.asarray(y_window, dtype=np.float64)
    if y.size < 20 or float(np.sum(y)) < 3.0:
        return None
    mean_y = max(float(np.mean(y)), 1e-5)
    x0 = np.array([math.log(0.4 * mean_y), 0.2, -0.7], dtype=np.float64)
    bounds = [(-12.0, 1.0), (-8.0, 8.0), (-8.0, 8.0)]

    res = minimize(
        _ingarch_nll_and_grad,
        x0,
        args=(y,),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": maxiter, "ftol": 1e-9},
    )
    if not res.success and not np.isfinite(res.fun):
        return None

    omega = math.exp(float(res.x[0]))
    s1 = 1.0 / (1.0 + math.exp(-float(res.x[1])))
    s2 = 1.0 / (1.0 + math.exp(-float(res.x[2])))
    p_sum = 0.98 * s1
    alpha = p_sum * s2
    beta = p_sum * (1.0 - s2)
    if not (math.isfinite(omega) and math.isfinite(alpha) and math.isfinite(beta)):
        return None
    return IngarchParams(omega=omega, alpha=alpha, beta=beta)


def estimate_ingarch_causal(
    events: pd.Series,
    *,
    bar_minutes: float = 5.0,
    window_hours: float = 48.0,
    refit_hours: float = 6.0,
    min_events: int = 12,
) -> pd.DataFrame:
    """Strictly causal rolling discrete-time INGARCH(1,1) self-excitation filter."""
    y = events.fillna(False).astype(np.float64).to_numpy()
    n = y.shape[0]
    window_bars = max(30, round((window_hours * 60.0) / max(bar_minutes, 1e-6)))
    refit_bars = max(1, round((refit_hours * 60.0) / max(bar_minutes, 1e-6)))
    min_ev = max(3, int(min_events))

    n_t = [math.nan] * n
    lam_t = [math.nan] * n
    fit_ok = [False] * n

    params: IngarchParams | None = None
    last_attempt = -refit_bars
    last_fit_ok = False
    lam_curr = 0.0
    branching = math.nan
    y_prev = 0.0

    for t, y_t in enumerate(y.tolist()):
        if params is not None:
            lam_curr = params.omega + params.alpha * y_prev + params.beta * lam_curr
            lam_t[t] = lam_curr
            n_t[t] = branching
            fit_ok[t] = last_fit_ok
        y_prev = y_t

        if t >= window_bars and (t - last_attempt) >= refit_bars:
            last_attempt = t
            win = y[max(0, t - window_bars + 1) : t + 1]
            if float(np.sum(win)) >= min_ev:
                fitted = fit_ingarch(win)
                if fitted is not None:
                    params = fitted
                    last_fit_ok = True
                    branching = params.branching_ratio
                    # Warm-start lambda recursion across the trailing window up to t
                    p_sum = min(params.alpha + params.beta, 0.98)
                    lam_curr = max(params.omega / max(1.0 - p_sum, 1e-4), 1e-6)
                    for y_k in win[:-1].tolist():
                        lam_curr = params.omega + params.alpha * y_k + params.beta * lam_curr
                else:
                    last_fit_ok = False
            else:
                last_fit_ok = False

    return pd.DataFrame(
        {
            "ingarch_n": np.array(n_t, dtype=np.float64),
            "ingarch_lambda": np.array(lam_t, dtype=np.float64),
            "ingarch_fit_ok": np.array(fit_ok, dtype=bool),
        },
        index=events.index,
    )


# ---------------------------------------------------------------------------
# Unified 3-Layer Regime Frame Builder
# ---------------------------------------------------------------------------

def build_regime_frame(
    decomp: pd.DataFrame,
    cfg: RegimeConfig | None = None,
    *,
    bar_freq: str | None = None,
    onchain_depeg_flag: pd.Series | None = None,
) -> pd.DataFrame:
    """Build complete strictly causal 3-layer regime frame from decomposition outputs."""
    cfg = cfg or RegimeConfig()
    idx = decomp.index
    bar_minutes = infer_bar_minutes(idx, bar_freq=bar_freq)

    # Layer 1: Zero-lag physical FX depeg gate
    depeg_df = detect_depeg_gate(
        decomp["fx_xsec"],
        fx_spot=decomp.get("fx_spot"),
        onchain_depeg_flag=onchain_depeg_flag,
        bar_minutes=bar_minutes,
        depeg_delta_bps=cfg.depeg_delta_bps,
        depeg_severe_bps=cfg.depeg_severe_bps,
        depeg_min_minutes=cfg.depeg_min_minutes,
        depeg_recover_bps=cfg.depeg_recover_bps,
        depeg_cooldown_minutes=cfg.depeg_cooldown_minutes,
    )

    # Layer 2: Vol-ratio + CUSUM + 2-state Markov filter
    db = pd.to_numeric(decomp["basis_raw"], errors="coerce").diff()
    fast_hl = max(2.0, (cfg.vol_fast_halflife_hours * 60.0) / bar_minutes)
    slow_hl = max(fast_hl * 2.0, (cfg.vol_slow_halflife_hours * 60.0) / bar_minutes)
    vol_fast = np.sqrt(db.pow(2).ewm(halflife=fast_hl, adjust=False, min_periods=5).mean())
    vol_slow = np.sqrt(db.pow(2).ewm(halflife=slow_hl, adjust=False, min_periods=10).mean()).shift(1)
    vol_ratio = (vol_fast / vol_slow.clip(lower=1e-6)).fillna(1.0).clip(lower=0.0, upper=25.0).rename("vol_ratio")

    z_basis = pd.to_numeric(decomp["z_innov"], errors="coerce").to_numpy(dtype=np.float64)
    z_fx = pd.to_numeric(decomp.get("fx_z_innov", pd.Series(np.nan, index=idx)), errors="coerce").to_numpy(dtype=np.float64)

    cusum_var, cusum_mean = _causal_cusum(z_basis, k_var=cfg.cusum_var_k, k_mean=cfg.cusum_mean_k)
    stress_prob = _online_markov_stress_filter(
        z_basis,
        z_fx,
        p00=cfg.markov_p00,
        p11=cfg.markov_p11,
        stress_vol_mult=cfg.markov_stress_vol_mult,
    )

    # Hysteresis regime state machine: calm | stress | depeg
    depeg_arr = depeg_df["depeg_flag"].to_numpy(dtype=bool)
    vr_arr = vol_ratio.to_numpy(dtype=np.float64)
    enter_stress = (
        depeg_arr
        | (stress_prob >= cfg.markov_enter_prob)
        | (vr_arr >= cfg.vol_ratio_enter)
        | (cusum_var >= cfg.cusum_var_h)
        | (cusum_mean >= cfg.cusum_mean_h)
    )
    exit_stress = (
        ~depeg_arr
        & (stress_prob <= cfg.markov_exit_prob)
        & (vr_arr <= cfg.vol_ratio_exit)
        & (cusum_var < cfg.cusum_var_h)
        & (cusum_mean < cfg.cusum_mean_h)
    )
    stress_flag: list[bool] = []
    in_stress = False
    for enter_t, exit_t in zip(enter_stress.tolist(), exit_stress.tolist(), strict=True):
        in_stress = not exit_t if in_stress else enter_t
        stress_flag.append(in_stress)
    regime_arr = np.select([depeg_arr, np.array(stress_flag, dtype=bool)], ["depeg", "stress"], default="calm")

    # Layer 3: Shock events and self-excitation (INGARCH + fixed bar-unit Hawkes)
    shock_event = (
        pd.Series(np.abs(z_basis) > float(cfg.event_z_threshold), index=idx, name="shock_event")
        .fillna(False)
        .astype(bool)
    )

    if cfg.enable_ingarch:
        ingarch_df = estimate_ingarch_causal(
            shock_event,
            bar_minutes=bar_minutes,
            window_hours=cfg.ingarch_window_hours,
            refit_hours=cfg.ingarch_refit_hours,
            min_events=cfg.ingarch_min_events,
        )
    else:
        ingarch_df = pd.DataFrame(
            {
                "ingarch_n": np.nan,
                "ingarch_lambda": np.nan,
                "ingarch_fit_ok": False,
            },
            index=idx,
        )

    if cfg.enable_hawkes:
        hawkes_df = estimate_hawkes_causal(
            shock_event,
            bar_minutes=bar_minutes,
            warmup_hours=cfg.hawkes_warmup_hours,
            window_hours=cfg.hawkes_window_hours,
            refit_hours=cfg.hawkes_refit_hours,
            min_events=cfg.hawkes_min_events,
            stability_epsilon=cfg.hawkes_stability_epsilon,
        )
    else:
        hawkes_df = pd.DataFrame(
            {
                "hawkes_n": np.nan,
                "hawkes_lambda": np.nan,
                "hawkes_mu": np.nan,
                "hawkes_alpha": np.nan,
                "hawkes_beta": np.nan,
                "hawkes_fit_ok": False,
            },
            index=idx,
        )

    # Combined self-excitation gating flags (max of discrete INGARCH and bar-unit Hawkes)
    se_n = pd.Series(
        np.fmax(
            ingarch_df["ingarch_n"].to_numpy(dtype=np.float64),
            hawkes_df["hawkes_n"].to_numpy(dtype=np.float64),
        ),
        index=idx,
        name="self_exciting_n",
    )
    se_widen = (
        (ingarch_df["ingarch_n"] >= cfg.ingarch_widen_n)
        | (hawkes_df["hawkes_n"] >= cfg.hawkes_widen_n)
    ).fillna(False).rename("self_exciting_widen")
    se_riskoff = (
        (ingarch_df["ingarch_n"] >= cfg.ingarch_riskoff_n)
        | (hawkes_df["hawkes_n"] >= cfg.hawkes_riskoff_n)
    ).fillna(False).rename("self_exciting_riskoff")

    return pd.concat(
        [
            depeg_df,
            vol_ratio,
            pd.Series(cusum_var, index=idx, name="cusum_var"),
            pd.Series(cusum_mean, index=idx, name="cusum_mean"),
            pd.Series(stress_prob, index=idx, name="stress_prob"),
            pd.Series(stress_flag, index=idx, name="stress_flag"),
            pd.Series(regime_arr, index=idx, name="regime", dtype="object"),
            shock_event,
            ingarch_df,
            hawkes_df,
            se_n,
            se_widen,
            se_riskoff,
        ],
        axis=1,
    )
