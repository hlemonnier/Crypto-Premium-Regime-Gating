# Crypto Cross-Quote Premium Decomposition & Regime Gating

When BTC trades at a premium in USDC, is BTC temporarily expensive on one book, or has USDC lost value? The distinction matters for a trader short `BTCUSDC` and long `BTCUSDT`. A sell-off in USDC can widen the spread just as a mean-reversion rule adds exposure.

## Executive Summary

The study compares a fixed-threshold trade, the same trade with a depeg circuit breaker, and a strategy that also accounts for funding, execution costs and volatility (`upgraded_v2`). The default simulation delays execution by one bar and assumes **1 bp per leg per side**, plus half-spread and impact.

- **Depeg risk.** During the March 2023 USDC depeg on Bybit spot, maximum drawdown was 1,381.7 bps for the baseline, 76.0 bps with the circuit breaker alone and 32.7 bps for v2. Even v2 lost 32.7 bps. This is one six-day episode.
- **Fixed rules over 12 months.** On Binance USD-M perpetuals (March 2024 through February 2025, 105,120 five-minute bars), v2 reduced maximum drawdown from 53.47 to 46.77 bps but earned less than the baseline (+12.28 vs. +20.49 bps). The depeg gate never triggered on this panel.
- **Walk-forward results.** With parameters selected on past data each month, v2 returned +63.10 bps over nine test months versus +34.20 bps for the baseline. The 95% bootstrap interval for the difference spans zero (−68.19 to +126.06 bps). The evidence for smaller tail losses is stronger than the evidence for higher returns.
- **Fee assumptions.** The model takes fees as an input. It does not establish that a standalone account could obtain those rates. At 4 bps per leg per side, v2 took no trades. The [fee and delay scenarios](#35-fee-and-delay-scenarios) show how the set of trades changes.

---

## 1. Problem Formulation & Economic Accounting

### Cross-Quote Decomposition
Let $P_t^{\text{BTC/USDC}}$ and $P_t^{\text{BTC/USDT}}$ denote bar-close trade prices of the USDC- and USDT-quoted BTC contracts. The raw log-premium decomposes into a common stablecoin FX factor, a slow carry/basis equilibrium, and a fast idiosyncratic microstructure dislocation:

$$p_{\text{raw}}(t) = \ln P_t^{\text{BTC/USDC}} - \ln P_t^{\text{BTC/USDT}} = f_{\text{FX}}(t) + b_{\text{eq}}(t) + u_{\text{BTC}}(t)$$

where $f_{\text{FX}}(t) = \ln(\text{USDT}_t / \text{USDC}_t) = -\ln(\text{USDCUSDT}_t)$ (positive when USDC trades below parity against USDT, reaching $+1,472\text{ bps}$ during the March 2023 SVB depeg) is estimated causally via an adaptive 1-D Kalman filter fusing cross-asset medians (`ETH`, `SOL`, `BNB` USDC/USDT spreads) with Binance spot `USDCUSDT` when available (`src/decomposition.py`).

### Exact Tradeable USD-Numeraire Accounting (`src/backtest.py`)
A common pitfall in cross-quote spread backtesting is evaluating PnL directly on the debiased signal $-\Delta \hat{u}_{\text{BTC}}(t)$ (an untradeable free FX hedge). All primary results use **Track A (Tradeable 2-Leg Direct Pair)** in exact USDT/USD numeraire:

- **Position convention**: $q_t > 0$ denotes **Short Premium** (Short `BTCUSDC` + Long `BTCUSDT`, profiting when $p_{\text{raw}}$ mean-reverts downward); $q_t < 0$ denotes **Long Premium** (Long `BTCUSDC` + Short `BTCUSDT`).
- **Mark-to-market pair return**: With simple bar percentage returns $r_t^{\text{USDC}}, r_t^{\text{USDT}}$ and stablecoin exchange rate $E_t = \text{USDC}_t / \text{USDT}_t$, translating the USDC-settled leg into USDT/USD numeraire yields:

$$r_t^{\text{pair, USD}} = -r_t^{\text{USDC}} \cdot \frac{E_t}{E_{t-1}} + r_t^{\text{USDT}}$$

### Funding and execution costs

Let $q_t$ be the target position and $\delta$ the execution delay in bars. The position held over bar $t$ earns the pair return and the funding differential. The newly executed position change incurs costs. With the default zero collateral weight, [the backtest](src/backtest.py) computes the net return in decimal units as

```math
r_t^{\mathrm{net}} = q_{t-1-\delta} \left(r_t^{\mathrm{pair,USD}} + \Delta F_t\right)
- 10^{-4} \left|\Delta q_{t-\delta}\right| c_{\text{1-way}}(t).
```

An order fills only in a bar where every leg trades. Otherwise it waits for the next such bar and the account keeps its current position. A position held through an outage takes the whole price move at the first bar where both legs have a price again.

For a short USDC leg and a long USDT leg, $\Delta F_t$ equals the USDC funding rate minus the USDT funding rate at settlement and zero between settlements. The spot study has no perpetual funding.

The [execution model](src/execution_model.py) sums the two leg costs in basis points. With the study's zero rebalancing surcharge, the one-way cost for one unit of pair turnover is

```math
c_{\text{1-way}}(t) =
\sum_{i \in \{\mathrm{USDC},\,\mathrm{USDT}\}}
\left[f_i + L_{i,t}\left(h_i + k\,\sigma_{i,t}\sqrt{\frac{Q}{V_{i,t}}}\right)\right].
```

For each leg $i$, $f_i$ is the exchange fee, $h_i$ the half-spread and $\sigma_{i,t}$ the lagged bar volatility, all in bps. $Q$ is the assumed order size per leg and $V_{i,t}$ is the lagged rolling median dollar volume **per bar**, subject to a floor. The depth multiplier $L_{i,t}$ scales only spread and impact. It defaults to one without depth data, as on the 12-month panel.

The [study configuration](configs/config.yaml) uses a USD 100,000 clip per leg, a 0.15 bp half-spread and $k = 0.25$. At 1 bp per leg per side, a full round trip costs **4 bps in fees alone**. Spread and impact apply on each execution. The four-leg hedge also pays for both ETH legs.

---

## 2. Methodology & Architecture

1. **Causal Adaptive State-Space Decomposition (`src/decomposition.py`)**:
   - Adaptive Kalman filter separates common stablecoin FX $f_{\text{FX}}(t)$ from BTC idiosyncratic basis $\hat{u}_{\text{BTC}}(t)$ with innovation-variance inflation on $>3\sigma$ shocks to respond more quickly to large moves.
2. **Three-Layer Causal Regime Gate (`src/regimes.py`)**:
   - **Layer 1 (Depeg Circuit Breaker)** uses the larger absolute deviation of the cross-asset FX proxy and the spot rate when available. It targets a flat position at 50 bps for 10 minutes or 100 bps on a single bar. Recovery requires 60 minutes at or below 25 bps. The execution delay still applies.
   - **Layer 2 (Volatility-CUSUM + 2-State Markov Filter)**: Causal EWMA vol-ratio (`0.5h / 12h`), two-sided variance/mean CUSUM, and causal 2-state Hamilton Markov filter (`P(stress) >= 0.80` enter / `<= 0.35` exit) scaling risk down (`0.5x` max size, `1.75x` entry hurdle) during non-depeg stress.
   - **Layer 3 (Self-Excitation Diagnostics)** tests a stationary Hawkes model with branching ratio $n_t = \alpha / \beta < 1$ and an `INGARCH(1,1)` count model on shocks above two innovation standard deviations in absolute value. This optional gate is disabled in v2.
3. **Carry- & Cost-Aware Hysteresis Control (`src/strategy.py`)**:
   - Estimates causal OU reversion horizon $\hat{\kappa}_t$ (without flipping negative bid-ask bounce $\hat{\rho} < 0$), combines expected basis reversion with expected 8h funding carry $\Delta F_t$, and enforces a **transaction-cost-aware no-trade hysteresis deadband** separating `{Enter, Hold, Flat, Risk-Off}` to eliminate sawtooth rebalancing chatter.
4. **Statistical Rigor (`src/stats.py`, `src/evaluation.py`)**:
   - Autocorrelation-adjusted Lo (2002) Newey-West Sharpe SE and $p$-values, Probabilistic Sharpe Ratio (PSR), Deflated Sharpe Ratio (DSR, Bailey & López de Prado 2014) adjusting for grid trial count $M$, and Politis-Romano stationary block-bootstrap 95% confidence intervals.
   - Strictly train-only (`oos_weight = 0.0`) expanding-window walk-forward with `24h` purge/embargo between train and OOS folds.

---

## 3. Empirical Results

> The committed tables and figures predate later fixes to outage P&L, fills at stale prices, one-sided funding settlements, costs at walk-forward parameter switches, the exit rule of the mean CUSUM and the Sortino formula. They have not been regenerated, so a new run can differ.

### 3.1 SVB Stablecoin Depeg (Bybit Spot 1m, Mar 2023)

The [one-minute episode](reports/tables/bybit_svb_depeg_2023_1m/ablation_metrics.csv) isolates the effect of the circuit breaker. Adding it to the baseline reduced maximum drawdown from 1,381.69 to 76.03 bps. The **97.6%** reduction to 32.72 bps compares the baseline with **all of v2**. The spot replay uses the same cost assumptions as the perpetual study and sets borrowing costs to zero.

![SVB Depeg Decomposition and Drawdown Control](reports/figures/fig1_svb_depeg_decomposition.png)

### 3.2 Purged & Embargoed 9-Month Walk-Forward Out-of-Sample (`binance_usdm_2024_2025_5m`)

Expanding window (`min_train_months = 3`, `24h` embargo, 9 monthly test folds `2024-06` through `2025-02`, `78,624` OOS 5-minute bars, strictly train-only 36-combination grid). Each strategy runs as one account that starts flat at the first test bar. When a new month selects different parameters, the account pays to trade from the old position to the new one.

| Strategy | OOS Cum Ret (bps) | MaxDD (bps) | Ann. Sharpe ± Lo SE | Lo $t$-stat ($p$) | PSR | DSR ($M$) | OOS Turnover |
|---|---:|---:|---:|---:|---:|---:|---:|
| `legacy_v1_honest_oos` | `-9,998.45` | `-9,998.45` | `-204.12 ± 1.95` | `-104.48` (`0.000`) | `0.000` | `0.000` (1) | — |
| `naive_2leg_oos` | `+34.20` | `-46.13` | `+0.243 ± 0.579` | `+0.42` (`0.674`) | `0.663` | `0.663` (1) | — |
| **`upgraded_v2_wf_oos`** | **`+63.10`** | **`-40.78`** | **`+0.607 ± 0.581`** | **`+1.05` (`0.296`)** | **`0.852`** | **`0.289` (36)** | **`34.32`** |

**Politis-Romano Stationary Block-Bootstrap 95% CIs (`upgraded_v2_wf_oos` minus `naive_2leg_oos`)**:
- $\Delta\text{Ann. Sharpe} = +0.364\ [-0.383, +1.103]$ ($P(\Delta\text{SR} > 0) = 85.6\%$)
- $\Delta\text{CumRet} = +28.90\text{ bps}\ [-68.19, +126.06]$
- $\Delta\text{MaxDD} = +5.35\text{ bps}\ [-8.88, +76.82]$
- **$\Delta\text{ES}_{95} = +0.474\text{ bps}\ [+0.383, +0.574]$** (statistically significant tail-risk reduction)

![Walk-Forward OOS Performance](reports/figures/fig2_walkforward_oos_equity.png)

### 3.3 Stress episodes with fixed parameters

All three windows use one-minute bars and a one-bar execution delay. Returns and maximum drawdowns are in bps. Each pair of columns compares the same strategies with no episode-specific recalibration.

| Episode | Baseline return | v2 return | Baseline MaxDD | v2 MaxDD |
|---|---:|---:|---:|---:|
| Bybit spot, USDC depeg (March 2023) | −88.33 | −32.72 | −1,381.69 | −32.72 |
| Binance, volatility shock (March 2024) | −2.97 | +3.94 | −27.31 | −13.06 |
| Binance, yen carry unwind (August 2024) | −35.45 | −4.69 | −54.03 | −23.32 |

The [paired bootstrap results](reports/tables/study_bootstrap_deltas.csv) put the improvement in maximum drawdown during the depeg at 1,349.0 bps (95% interval +401.2 to +1,981.4 bps). Resampling one episode cannot establish how the gate will perform in the next depeg.

### 3.4 Which controls matter?

This comparison uses the full 12-month Binance panel with fixed parameters, a five-minute delay and a 1 bp fee per leg per side. These results cover a different window and selection procedure from the nine-month walk-forward test.

| Two-leg strategy | Net return (bps) | Funding (bps) | Costs (bps) | MaxDD (bps) | Trades | Turnover |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (`01`) | +20.49 | −47.9 | 292.1 | −53.47 | 41 | 82.0 |
| Baseline + depeg gate (`02`) | +20.49 | −47.9 | 292.1 | −53.47 | 41 | 82.0 |
| **Full two-leg strategy (`05_upgraded_v2`)** | **+12.28** | **+19.4** | **321.1** | **−46.77** | **52** | **97.7** |

The gate alone made no difference on the 12-month panel. The full strategy improved funding by 67.3 bps, but higher costs and lower gross trading P&L more than offset that gain. Net return compounds bar returns. Funding and costs are sums.

![Two-leg strategy comparison and stress episodes](reports/figures/fig3_ablation_and_stress.png)

**Other variants.** Adding INGARCH/Hawkes to v2 (`06`) raised net return to +16.09 bps with the same maximum drawdown to two decimals. The four-leg BTC–ETH hedge (`07`) changes the portfolio and lost 39.34 bps in four trades. The [full eight-variant table](reports/tables/binance_usdm_2024_2025_5m/ablation_metrics.csv) retains the legacy strategy, Kalman filter and cost/carry ablations, including losses.

### 3.5 Fee and delay scenarios

Each row sets the same fee on both legs, per side. These are **assumed rates**. The simulation neither assigns a VIP tier nor models maker queue priority or fill probability. The zero-fee row still charges spread and market impact, and zero delay assumes execution at the signal close.

| Fee (bps) | v2, 0 min | v2, 5 min | v2, 10 min | v2, 25 min | Baseline, 5 min | v2 trades, 5 min |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | +242.7 | +88.5 | +54.3 | +9.9 | +186.3 | 172 |
| 0.5 | +66.8 | −32.9 | −67.7 | −103.8 | +103.0 | 92 |
| **1.0** | +76.2 | **+12.3** | −17.1 | −40.8 | **+20.5** | **52** |
| 2.0 | +43.5 | +12.5 | +9.9 | +1.0 | −142.6 | 15 |
| 4.0 | 0.0 | 0.0 | 0.0 | 0.0 | −461.0 | 0 |

Returns are in cumulative bps over 12 months. With a five-minute delay, the baseline makes 41 trades at every fee. The [fee sweep](reports/tables/fee_latency_sensitivity.csv) recalculates v2's entry threshold at each rate, so the trades change and returns need not decrease monotonically. At 4 bps, the zero return comes from staying flat.

**Could this book earn the assumed fee?** At 1 bp, v2 records 97.73 units of turnover. Treating one unit as USD 100,000 per leg implies USD 19.55 million of gross two-leg volume for the year. Across complete rolling 30-day windows, median volume was **USD 1.56 million** and peak volume was **USD 3.40 million**. These estimates count both legs and assume fills at the model size. They do not establish eligibility for a particular fee schedule.

Other strategies on the same account could affect pricing. Even with lower fees, a desk would still have to weigh the return against other uses of its capital.

<details>
<summary>Reproduce the 30-day volume estimate</summary>

After fetching the Binance panel, run this from the repository root. The calculation uses absolute changes in executed position, including partial resizes, at five-minute intervals.

```python
from src.pipeline import load_config, run_single_dataset

cfg = load_config("configs/config.yaml")
run = run_single_dataset("data/processed/binance_usdm_2024_2025_5m", cfg)
turnover = run["logs"]["05_upgraded_v2"]["turnover"]
volume = 2 * cfg["backtest"]["order_notional_usd"] * turnover
rolling = volume.rolling("30D", min_periods=30 * 24 * 12).sum()
print(volume.sum(), rolling.median(), rolling.max())
```

</details>

![Fee and execution delay sensitivity](reports/figures/fig4_fee_latency_capacity.png)

### 3.6 Regime & Self-Excitation Diagnostics (August 2024 Yen Unwind, 1m)

Bar-unit exponential Hawkes MLE converges on **85.7%** of rolling windows on Yen Unwind with strictly stationary $n_t \le 0.564$, remaining below the `0.65` widen threshold while Layer-2 EWMA vol-ratio and Markov stress gating cleanly throttle risk without sawtooth position chatter (`4` trades, `7.0` turnover vs. `3,071` in legacy v1). On the 12-month panel the fit converges on `99.7%` of windows and $n_t$ peaks at `0.979`, above the `0.85` risk-off threshold of the optional gate:

![Regime and Self-Excitation Diagnostics](reports/figures/fig5_regime_diagnostics.png)

---

## 4. Quickstart & Full Reproducibility

### Offline Quickstart (Fresh Clone — Zero Network Required)

A compact real-market fixture (`data/fixtures/bybit_svb_depeg_2023_5m.parquet`, `141 KB`, 864 bar-close UTC 5-minute rows covering the March 2023 SVB USDC depeg) is committed in git so tests and single-dataset runs work out of the box:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Run full invariant-driven pytest suite (0 skips, real pyarrow I/O)
python3 -m pytest -v -ra

# 2. Run pipeline offline on the committed SVB depeg fixture
python3 -m src.pipeline --dataset data/fixtures/bybit_svb_depeg_2023_5m.parquet --output-dir reports/runs/fixture_demo
```

### Full 12-Month Real Market Reproduction (Public Archives)

Downloads public historical trade klines, 8-hour funding rates, spot `USDCUSDT` klines, and $\pm 1\%$ depth telemetry from `data.binance.vision` and Bybit v5 API, runs the full study (12m Binance 5m + three 1m stress episodes + 9-month purged walk-forward + fee/latency grid), and regenerates all tables and figures. The published intervals use 1,000 bootstrap replications. The CLI defaults to 500.

```bash
python3 -m src.fetch_study_data
python3 -m src.pipeline --study --config configs/config.yaml --n-boot 1000 --output-dir reports/tables
python3 -m src.plots --tables-dir reports/tables --output-dir reports/figures
```

---

## 5. Repository Structure

```text
├── configs/
│   └── config.yaml                       # Leak-free study configuration & walk-forward grid
├── data/
│   └── fixtures/                         # Committed 141 KB real SVB 5m fixture for offline CI/quickstart
├── notebooks/
│   └── 01_report.ipynb                   # Lightweight reproducible walkthrough notebook
├── reports/
│   ├── figures/                          # Curated publication figures (fig1..fig5)
│   └── tables/                           # Curated CSV/JSON study tables (heavy parquets gitignored)
├── src/
│   ├── utils.py                          # Shared UTC ms/us parser, bar-close alignment, I/O helpers
│   ├── data_ingest.py                    # Causal bounded OHLCV sanitization & uniform bar grids
│   ├── binance_data.py                   # Binance archive klines, 8h funding, USDCUSDT spot & bookDepth
│   ├── bybit_data.py                     # Bybit v5 cached spot kline fetcher & fixture builder
│   ├── onchain.py                        # Optional daily DefiLlama cross-check (calendar-lagged)
│   ├── fetch_study_data.py               # Reproducible CLI for all 4 real market datasets
│   ├── execution_model.py                # Causal fee + half-spread + sqrt-impact & liquidity model
│   ├── decomposition.py                  # Adaptive causal Kalman FX / idiosyncratic basis decomposition
│   ├── regimes.py                        # 3-layer gate: depeg breaker, CUSUM/Markov, Hawkes & INGARCH
│   ├── strategy.py                       # Causal OU horizon, carry-aware edge & hysteresis deadband
│   ├── backtest.py                       # Track A (2-leg USD-numeraire) & Track B (4-leg RV) engine
│   ├── stats.py                          # Lo Newey-West SE, PSR, DSR, Politis-Romano block bootstrap
│   ├── evaluation.py                     # Strategy comparisons, purged walk-forward, fee/latency sensitivity
│   ├── pipeline.py                       # End-to-end single-dataset & full-study CLI
│   └── plots.py                          # Publication figure generator CLI
├── tests/                                # Modular invariant-driven pytest suite (0 skips)
├── .github/workflows/tests.yml           # Python 3.11/3.12 CI workflow
├── pyproject.toml
└── requirements.txt
```

---

## 6. Limitations & Next Research Directions

- **Sample Length vs. Multiple-Testing Power**: 9 OOS months yields $SE(\text{SR}) \approx 0.58$; reaching 95% DSR confidence at $M = 36$ requires either 3+ years of cross-quote perpetual history (as USDC-margined liquidity matures) or a cross-sectional panel across `BTC`, `ETH`, `SOL`, and `BNB` rather than single-asset `BTC`.
- **Execution Telemetry**: Binance `bookDepth` provides 30-second $\pm 1\%\text{..}\pm 5\%$ depth bands (not tick-level L2 order-book replay). Live deployment would calibrate maker fill probabilities and queue adverse selection directly against L2/L3 exchange feeds.
- **Stablecoin Margin & Collateral Haircuts**: `backtest.py` supports explicit `usdc_collateral_weight` translation sensitivity; desks running USDC-margined inventory should include explicit cross-collateral conversion costs and borrow limits during depeg stress.
