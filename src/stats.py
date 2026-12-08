"""Institutional statistical inference for strategy evaluation.

Implements:
- Lo (2002) Newey-West autocorrelation-adjusted Sharpe standard errors & t-stats
  combined with Mertens (2002) non-normality (skew/kurtosis) adjustment.
- Probabilistic Sharpe Ratio (PSR) and Deflated Sharpe Ratio (DSR,
  Bailey & Lopez de Prado 2014) adjusting for multiple testing trial count M.
- Politis & Romano (1994) paired stationary block bootstrap for 95% confidence
  intervals and p-values on strategy deltas (Sharpe, CumReturn, MaxDD, ES95).
- Standard risk/tail metrics: MaxDD, Calmar, Sortino, Expected Shortfall (ES95).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import norm

EULER_MASCHERONI = 0.5772156649015329


def periods_per_year_from_freq(bar_freq: str) -> float:
    td = pd.to_timedelta(bar_freq)
    sec = float(td.total_seconds())
    if sec <= 0.0:
        raise ValueError(f"bar_freq must be positive, got {bar_freq!r}")
    return (365.25 * 24.0 * 3600.0) / sec


def _clean_returns(returns: pd.Series | np.ndarray) -> np.ndarray:
    arr = np.asarray(returns, dtype=np.float64)
    return arr[np.isfinite(arr)]


def sample_sharpe(returns: pd.Series | np.ndarray, *, periods_per_year: float = 1.0) -> float:
    """Sample Sharpe ratio using unbiased std (ddof=1)."""
    r = _clean_returns(returns)
    if r.size < 2:
        return 0.0
    std = float(np.std(r, ddof=1))
    if not math.isfinite(std) or std <= 1e-15:
        return 0.0
    mean = float(np.mean(r))
    return float((mean / std) * math.sqrt(max(periods_per_year, 1.0)))


def newey_west_lrv_ratio(returns: np.ndarray, max_lag: int | None = None) -> float:
    """Bartlett-kernel long-run variance ratio 1 + 2 * sum w_k * rho_k (Lo 2002)."""
    r = _clean_returns(returns)
    n = r.size
    if n < 10:
        return 1.0
    centered = r - float(np.mean(r))
    var = float(np.dot(centered, centered) / n)
    if var <= 1e-20:
        return 1.0

    if max_lag is None:
        # Newey-West (1994) automatic bandwidth: floor(4 * (n / 100)^(2/9))
        lag = int(math.floor(4.0 * ((n / 100.0) ** (2.0 / 9.0))))
    else:
        lag = int(max_lag)
    lag = max(0, min(lag, n // 4))
    if lag == 0:
        return 1.0

    lrv_ratio = 1.0
    for k in range(1, lag + 1):
        weight = 1.0 - (k / (lag + 1.0))
        cov_k = float(np.dot(centered[k:], centered[:-k]) / n)
        rho_k = cov_k / var
        lrv_ratio += 2.0 * weight * rho_k

    # Guard against finite-sample negative variance estimates
    return float(max(lrv_ratio, 0.25))


def lo_sharpe_inference(
    returns: pd.Series | np.ndarray,
    *,
    periods_per_year: float,
    max_lag: int | None = None,
) -> dict[str, float]:
    """Compute Lo (2002) + Mertens (2002) autocorrelation- & tail-adjusted Sharpe SE."""
    r = _clean_returns(returns)
    n = r.size
    if n < 5:
        return {
            "sharpe_bar": 0.0,
            "sharpe_ann": 0.0,
            "se_sharpe_bar": float("nan"),
            "se_sharpe_ann": float("nan"),
            "t_stat_lo": 0.0,
            "p_value_lo": 1.0,
            "lrv_ratio": 1.0,
            "skewness": 0.0,
            "excess_kurtosis": 0.0,
        }

    mean = float(np.mean(r))
    std = float(np.std(r, ddof=1))
    if not math.isfinite(std) or std <= 1e-15:
        return {
            "sharpe_bar": 0.0,
            "sharpe_ann": 0.0,
            "se_sharpe_bar": float("nan"),
            "se_sharpe_ann": float("nan"),
            "t_stat_lo": 0.0,
            "p_value_lo": 1.0,
            "lrv_ratio": 1.0,
            "skewness": 0.0,
            "excess_kurtosis": 0.0,
        }

    sr_bar = mean / std
    ann = math.sqrt(max(periods_per_year, 1.0))
    sr_ann = sr_bar * ann

    z = (r - mean) / std
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))  # raw kurtosis (3 for Gaussian)
    excess_kurt = kurt - 3.0

    # Mertens (2002) non-normality factor * Lo (2002) Bartlett LRV ratio
    non_norm = max(1.0 - skew * sr_bar + ((kurt - 1.0) / 4.0) * (sr_bar * sr_bar), 0.1)
    lrv_ratio = newey_west_lrv_ratio(r, max_lag=max_lag)
    se_bar = math.sqrt((non_norm * lrv_ratio) / max(n - 1, 1))
    se_ann = se_bar * ann

    t_stat = sr_bar / se_bar if se_bar > 1e-15 else 0.0
    p_val = float(2.0 * norm.sf(abs(t_stat)))

    return {
        "sharpe_bar": float(sr_bar),
        "sharpe_ann": float(sr_ann),
        "se_sharpe_bar": float(se_bar),
        "se_sharpe_ann": float(se_ann),
        "t_stat_lo": float(t_stat),
        "p_value_lo": p_val,
        "lrv_ratio": float(lrv_ratio),
        "skewness": float(skew),
        "excess_kurtosis": float(excess_kurt),
    }


def probabilistic_sharpe_ratio(
    returns: pd.Series | np.ndarray,
    *,
    sr_benchmark_bar: float = 0.0,
    max_lag: int | None = None,
) -> float:
    """Probabilistic Sharpe Ratio PSR(SR*) = P(true SR > SR*) with Lo + Mertens SE."""
    inf = lo_sharpe_inference(returns, periods_per_year=1.0, max_lag=max_lag)
    se = inf["se_sharpe_bar"]
    if not math.isfinite(se) or se <= 1e-15:
        return 0.5
    z_score = (inf["sharpe_bar"] - float(sr_benchmark_bar)) / se
    return float(norm.cdf(z_score))


def deflated_sharpe_ratio(
    returns: pd.Series | np.ndarray,
    *,
    n_trials: int,
    trial_sr_std_bar: float | None = None,
    max_lag: int | None = None,
) -> dict[str, float]:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014) adjusting for M trials.

    Computes the expected maximum Sharpe under the zero-alpha null across
    ``n_trials`` independent strategy trials and evaluates PSR against that
    haircut threshold.
    """
    m = max(1, int(n_trials))
    inf = lo_sharpe_inference(returns, periods_per_year=1.0, max_lag=max_lag)
    se_bar = inf["se_sharpe_bar"]
    if not math.isfinite(se_bar) or se_bar <= 1e-15:
        return {"dsr": 0.5, "sr0_haircut_bar": 0.0, "n_trials": float(m)}

    if m == 1:
        sr0_bar = 0.0
    else:
        sigma_trials = float(trial_sr_std_bar) if (trial_sr_std_bar is not None and trial_sr_std_bar > 0) else se_bar
        z1 = float(norm.ppf(1.0 - 1.0 / m))
        z2 = float(norm.ppf(1.0 - 1.0 / (m * math.e)))
        sr0_bar = sigma_trials * ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2)

    dsr = float(norm.cdf((inf["sharpe_bar"] - sr0_bar) / se_bar))
    return {
        "dsr": dsr,
        "sr0_haircut_bar": float(sr0_bar),
        "n_trials": float(m),
    }


def max_drawdown_from_returns(returns: np.ndarray) -> float:
    """Exact compounded percentage max drawdown in [-1, 0]."""
    r = _clean_returns(returns)
    if r.size == 0:
        return 0.0
    eq = np.cumprod(1.0 + np.clip(r, -0.999999, None))
    peak = np.maximum.accumulate(np.maximum(eq, 1.0))
    dd = (eq / peak) - 1.0
    return float(np.min(dd))


def expected_shortfall(returns: np.ndarray, *, alpha: float = 0.05) -> float:
    """Lower-tail Expected Shortfall (CVaR) at level alpha (negative = loss)."""
    r = _clean_returns(returns)
    if r.size == 0:
        return 0.0
    q = float(np.quantile(r, alpha))
    tail = r[r <= q]
    return float(np.mean(tail)) if tail.size > 0 else q


def stationary_block_bootstrap_delta(
    returns_a: pd.Series | np.ndarray,
    returns_b: pd.Series | np.ndarray,
    *,
    periods_per_year: float,
    n_boot: int = 1000,
    avg_block_len: int | None = None,
    seed: int = 42,
) -> dict[str, float]:
    """Politis & Romano (1994) paired stationary block bootstrap for (A - B) deltas.

    Preserves both serial autocorrelation (via geometric random block lengths)
    and contemporaneous cross-strategy correlation (via paired resampling).
    """
    a = np.asarray(returns_a, dtype=np.float64)
    b = np.asarray(returns_b, dtype=np.float64)
    valid = np.isfinite(a) & np.isfinite(b)
    a = a[valid]
    b = b[valid]
    n = a.size

    if n < 20:
        return {
            "delta_sharpe_ann": 0.0,
            "delta_sharpe_ci_low": float("nan"),
            "delta_sharpe_ci_high": float("nan"),
            "delta_sharpe_p_gt0": float("nan"),
            "delta_cum_return": 0.0,
            "delta_cum_return_ci_low": float("nan"),
            "delta_cum_return_ci_high": float("nan"),
            "delta_max_dd": 0.0,
            "delta_max_dd_ci_low": float("nan"),
            "delta_max_dd_ci_high": float("nan"),
            "delta_es95_bps": 0.0,
            "delta_es95_ci_low_bps": float("nan"),
            "delta_es95_ci_high_bps": float("nan"),
        }

    block_len = int(avg_block_len) if avg_block_len is not None else max(6, int(round(n ** (1.0 / 3.0))))
    p_restart = 1.0 / float(max(block_len, 1))
    rng = np.random.default_rng(int(seed))
    ann = math.sqrt(max(periods_per_year, 1.0))

    # Observed deltas
    obs_sr = sample_sharpe(a, periods_per_year=periods_per_year) - sample_sharpe(b, periods_per_year=periods_per_year)
    obs_cum = float(np.prod(1.0 + np.clip(a, -0.999999, None)) - np.prod(1.0 + np.clip(b, -0.999999, None)))
    obs_mdd = max_drawdown_from_returns(a) - max_drawdown_from_returns(b)
    obs_es = (expected_shortfall(a) - expected_shortfall(b)) * 1e4

    b_sr = np.empty(n_boot, dtype=np.float64)
    b_cum = np.empty(n_boot, dtype=np.float64)
    b_mdd = np.empty(n_boot, dtype=np.float64)
    b_es = np.empty(n_boot, dtype=np.float64)

    # Generate stationary block bootstrap samples using geometric block lengths
    # Vectorized over blocks (orders of magnitude faster than per-bar Python loops).
    for k in range(n_boot):
        n_blocks_est = max(16, int(math.ceil((n / max(block_len, 1)) * 2.5)))
        lengths = rng.geometric(p_restart, size=n_blocks_est)
        while int(np.sum(lengths)) < n:
            lengths = np.concatenate([lengths, rng.geometric(p_restart, size=n_blocks_est)])
        cum_len = np.cumsum(lengths)
        cut = int(np.searchsorted(cum_len, n, side="left")) + 1
        lengths = lengths[:cut]
        starts = rng.integers(0, n, size=cut)

        # Build wrapped index vector of length >= n and slice to n
        total = int(np.sum(lengths))
        offsets = np.arange(total, dtype=np.int64)
        block_starts_pos = np.concatenate([[0], np.cumsum(lengths)[:-1]])
        rep_starts = np.repeat(starts, lengths)
        rep_base = np.repeat(block_starts_pos, lengths)
        idx = ((rep_starts + (offsets - rep_base)) % n)[:n]

        sa = a[idx]
        sb = b[idx]

        std_a = float(np.std(sa, ddof=1))
        std_b = float(np.std(sb, ddof=1))
        sr_a = (float(np.mean(sa)) / std_a) * ann if std_a > 1e-15 else 0.0
        sr_b = (float(np.mean(sb)) / std_b) * ann if std_b > 1e-15 else 0.0
        b_sr[k] = sr_a - sr_b
        b_cum[k] = float(np.prod(1.0 + np.clip(sa, -0.999999, None)) - np.prod(1.0 + np.clip(sb, -0.999999, None)))
        b_mdd[k] = max_drawdown_from_returns(sa) - max_drawdown_from_returns(sb)
        b_es[k] = (expected_shortfall(sa) - expected_shortfall(sb)) * 1e4

    return {
        "delta_sharpe_ann": float(obs_sr),
        "delta_sharpe_ci_low": float(np.quantile(b_sr, 0.025)),
        "delta_sharpe_ci_high": float(np.quantile(b_sr, 0.975)),
        "delta_sharpe_p_gt0": float(np.mean(b_sr > 0.0)),
        "delta_cum_return": float(obs_cum),
        "delta_cum_return_ci_low": float(np.quantile(b_cum, 0.025)),
        "delta_cum_return_ci_high": float(np.quantile(b_cum, 0.975)),
        "delta_max_dd": float(obs_mdd),
        "delta_max_dd_ci_low": float(np.quantile(b_mdd, 0.025)),
        "delta_max_dd_ci_high": float(np.quantile(b_mdd, 0.975)),
        "delta_es95_bps": float(obs_es),
        "delta_es95_ci_low_bps": float(np.quantile(b_es, 0.025)),
        "delta_es95_ci_high_bps": float(np.quantile(b_es, 0.975)),
    }
