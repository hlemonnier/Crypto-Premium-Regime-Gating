"""Institutional statistical inference for strategy evaluation.

Implements:
- Lo (2002) Newey-West autocorrelation-adjusted annual Sharpe ratios, standard
  errors & t-stats combined with Mertens (2002) non-normality (skew/kurtosis)
  adjustment.
- Probabilistic Sharpe Ratio (PSR) and Deflated Sharpe Ratio (DSR,
  Bailey & Lopez de Prado 2014) adjusting for multiple testing trial count M.
- Politis & Romano (1994) paired stationary block bootstrap for 95% confidence
  intervals and p-values on strategy deltas (Sharpe, CumReturn, MaxDD, ES95).
- Standard risk/tail metrics: MaxDD, Calmar, Sortino, Expected Shortfall (ES95).
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping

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


def _automatic_lag(n: int) -> int:
    """Newey-West (1994) automatic bandwidth: floor(4 * (n / 100)^(2/9))."""
    return math.floor(4.0 * ((n / 100.0) ** (2.0 / 9.0)))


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

    lag = _automatic_lag(n) if max_lag is None else int(max_lag)
    lag = max(0, min(lag, n // 4))
    if lag == 0:
        return 1.0

    lrv_ratio = 1.0
    for k in range(1, lag + 1):
        weight = 1.0 - (k / (lag + 1.0))
        cov_k = float(np.dot(centered[k:], centered[:-k]) / n)
        rho_k = cov_k / var
        lrv_ratio += 2.0 * weight * rho_k

    # Bartlett weights cannot give a negative variance. Only keep the ratio away from zero.
    return float(max(lrv_ratio, 1e-6))


def lo_sharpe_inference(
    returns: pd.Series | np.ndarray,
    *,
    periods_per_year: float,
    max_lag: int | None = None,
) -> dict[str, float]:
    """Compute Lo (2002) + Mertens (2002) autocorrelation- & tail-adjusted Sharpe inference.

    The annual Sharpe is sharpe_bar * sqrt(periods_per_year / lrv_ratio). Without the ratio, the
    price bounce between intraday bars counts as risk although it cancels within hours. The
    default bandwidth therefore spans at least one day of bars.
    """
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

    z = (r - mean) / std
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))  # raw kurtosis (3 for Gaussian)
    excess_kurt = kurt - 3.0

    # Mertens (2002) non-normality factor * Lo (2002) Bartlett LRV ratio
    non_norm = max(1.0 - skew * sr_bar + ((kurt - 1.0) / 4.0) * (sr_bar * sr_bar), 0.1)
    if max_lag is None:
        max_lag = max(_automatic_lag(n), round(periods_per_year / 365.25))
    lrv_ratio = newey_west_lrv_ratio(r, max_lag=max_lag)
    ann = math.sqrt(max(periods_per_year, 1.0) / lrv_ratio)
    sr_ann = sr_bar * ann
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
    inference: dict[str, float] | None = None,
) -> float:
    """Probabilistic Sharpe Ratio PSR(SR*) = P(true SR > SR*) with Lo + Mertens SE.

    ``inference`` is an optional lo_sharpe_inference result for the same returns and lag.
    """
    inf = inference or lo_sharpe_inference(returns, periods_per_year=1.0, max_lag=max_lag)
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
    inference: dict[str, float] | None = None,
) -> dict[str, float]:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014) adjusting for M trials.

    Computes the expected maximum Sharpe under the zero-alpha null across
    ``n_trials`` independent strategy trials and evaluates PSR against that
    haircut threshold. ``inference`` is an optional lo_sharpe_inference result
    for the same returns and lag.
    """
    m = max(1, int(n_trials))
    inf = inference or lo_sharpe_inference(returns, periods_per_year=1.0, max_lag=max_lag)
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


def _equity_curve(r: np.ndarray) -> np.ndarray:
    """Compounded equity of finite returns, starting from 1."""
    return np.cumprod(1.0 + np.clip(r, -0.999999, None))


def _max_drawdown(equity: np.ndarray) -> float:
    """Largest fall of an equity curve below its running peak, which starts at 1."""
    peak = np.maximum.accumulate(np.concatenate([[1.0], equity]))[1:]
    return float(np.min(equity / peak)) - 1.0


def max_drawdown_from_returns(returns: np.ndarray) -> float:
    """Exact compounded percentage max drawdown in [-1, 0]."""
    r = _clean_returns(returns)
    if r.size == 0:
        return 0.0
    return _max_drawdown(_equity_curve(r))


def _lower_tail_mean(r: np.ndarray, alpha: float) -> float:
    """Mean of the worst alpha share of finite returns, counting a partial last observation by its share.

    Averaging every return at or below the quantile would instead include all flat bars of an
    account that loses money in fewer than alpha of its bars.
    """
    tail_size = alpha * r.size
    k = min(int(tail_size), r.size - 1)
    ordered = np.partition(r, k)
    return float((np.sum(ordered[:k]) + (tail_size - k) * ordered[k]) / tail_size)


def expected_shortfall(returns: np.ndarray, *, alpha: float = 0.05) -> float:
    """Lower-tail Expected Shortfall (CVaR) at level alpha (negative = loss)."""
    r = _clean_returns(returns)
    if r.size == 0:
        return 0.0
    return _lower_tail_mean(r, alpha)


def _stationary_bootstrap_paths(n: int, *, block_len: int, n_boot: int, seed: int) -> Iterator[np.ndarray]:
    """Yield ``n_boot`` index paths of length n, made of wrapped blocks with geometric lengths."""
    rng = np.random.default_rng(int(seed))
    p_restart = 1.0 / float(max(block_len, 1))
    n_blocks_est = max(16, math.ceil((n / max(block_len, 1)) * 2.5))
    offsets = np.arange(n, dtype=np.int64)

    for _ in range(n_boot):
        lengths = rng.geometric(p_restart, size=n_blocks_est)
        while int(np.sum(lengths)) < n:
            lengths = np.concatenate([lengths, rng.geometric(p_restart, size=n_blocks_est)])
        ends = np.cumsum(lengths)
        cut = int(np.searchsorted(ends, n, side="left")) + 1
        lengths = lengths[:cut]
        starts = rng.integers(0, n, size=cut)

        # Bar t of the path sits t - block_begin bars after its block's start, and wraps at n at most once
        block_begin = ends[:cut] - lengths
        path = np.repeat(starts - block_begin, lengths)[:n] + offsets
        path[path >= n] -= n
        yield path


def _path_statistics(r: np.ndarray, ann: float) -> tuple[float, float, float, float]:
    """Annualized Sharpe, final equity, max drawdown and ES95 of finite returns."""
    std = float(np.std(r, ddof=1))
    sharpe = (float(np.mean(r)) / std) * ann if std > 1e-15 else 0.0
    equity = _equity_curve(r)
    return sharpe, float(equity[-1]), _max_drawdown(equity), _lower_tail_mean(r, 0.05)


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
    Annual Sharpe ratios are scaled like lo_sharpe_inference, with each
    series' own observed long-run variance ratio.
    """
    return stationary_block_bootstrap_deltas(
        returns_a,
        {"b": returns_b},
        periods_per_year=periods_per_year,
        n_boot=n_boot,
        avg_block_len=avg_block_len,
        seed=seed,
    )["b"]


def stationary_block_bootstrap_deltas(
    returns_a: pd.Series | np.ndarray,
    benchmarks: Mapping[str, pd.Series | np.ndarray],
    *,
    periods_per_year: float,
    n_boot: int = 1000,
    avg_block_len: int | None = None,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """stationary_block_bootstrap_delta of A against several benchmarks on the same resampled paths.

    Bars where any of the series is missing are dropped for all of them.
    """
    series = [np.asarray(r, dtype=np.float64) for r in (returns_a, *benchmarks.values())]
    valid = np.logical_and.reduce([np.isfinite(r) for r in series])
    series = [r[valid] for r in series]
    n = series[0].size

    if n < 20:
        too_short = {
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
        return {name: dict(too_short) for name in benchmarks}

    block_len = int(avg_block_len) if avg_block_len is not None else max(6, round(n ** (1.0 / 3.0)))
    # Resampled paths break the serial dependence at block edges, so the observed ratio scales them all
    lag = max(_automatic_lag(n), round(periods_per_year / 365.25))
    ann = [math.sqrt(max(periods_per_year, 1.0) / newey_west_lrv_ratio(r, max_lag=lag)) for r in series]

    observed = np.array([_path_statistics(r, scale) for r, scale in zip(series, ann, strict=True)])
    resampled = np.empty((n_boot, *observed.shape), dtype=np.float64)
    for k, path in enumerate(_stationary_bootstrap_paths(n, block_len=block_len, n_boot=n_boot, seed=seed)):
        for j, r in enumerate(series):
            resampled[k, j] = _path_statistics(r[path], ann[j])

    deltas: dict[str, dict[str, float]] = {}
    for j, name in enumerate(benchmarks, start=1):
        obs_sr, obs_cum, obs_mdd, obs_es = observed[0] - observed[j]
        b_sr, b_cum, b_mdd, b_es = (resampled[:, 0] - resampled[:, j]).T
        deltas[name] = {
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
            "delta_es95_bps": float(obs_es * 1e4),
            "delta_es95_ci_low_bps": float(np.quantile(b_es * 1e4, 0.025)),
            "delta_es95_ci_high_bps": float(np.quantile(b_es * 1e4, 0.975)),
        }
    return deltas
