# Crypto Cross-Quote Premium Decomposition & Regime Gating

Empirical microstructure and statistical arbitrage study of cross-quote perpetual and spot basis dynamics (`BTCUSDC` vs. `BTCUSDT`) across 12 continuous months of Binance USD-M perpetual futures (`2024-03` to `2025-02`, 5-minute bars, 105,120 observations) and three 1-minute high-stress episodes (March 2023 SVB USDC depeg on Bybit Spot, March 2024 Binance volatility shock, and August 2024 Yen carry unwind).

---

## Executive Summary

Trading the cross-quote spread `BTCUSDC` vs. `BTCUSDT` mixes two fundamentally distinct risks: mean-reverting idiosyncratic liquidity dislocations and persistent quote-currency (stablecoin FX) depeg risk. Naive mean reversion harvests calm-regime basis noise until a stablecoin depeg (e.g., Silicon Valley Bank, March 2023: `+1,472 bps`) triggers a catastrophic drawdown (`-1,381.7 bps`), while uncalibrated high-frequency gating bleeds out to transaction costs (`-9,999.9 bps` over 12 months under realistic tradeable accounting).

This repository implements a strictly causal, leak-free research pipeline with exact USD-numeraire mark-to-market accounting, real 8-hour perpetual funding cashflows, realistic fee + spread + square-root impact modeling, and purged/embargoed expanding-window walk-forward validation.

**Key Empirical Findings** (1-bar execution delay, real 8h funding, `1.0 bps/leg` VIP fee + spread + $\sqrt{\text{impact}}$):

- **Tail-Risk & Depeg Protection (Statistically Significant)**:
  - During the March 2023 SVB USDC depeg (`bybit_svb_depeg_2023_1m`), Layer-1 causal circuit-breaker gating cuts tradeable 2-leg MaxDD by **97.6%** (`-1,381.7 bps` $\to$ `-32.7 bps`; stationary block-bootstrap $\Delta\text{MaxDD} = +1,349.0\text{ bps}\ [+401.2, +1,981.4]$, $\Delta\text{ES}_{95} = +18.56\text{ bps}\ [+14.63, +23.46]$), with **0 false depeg triggers** across the entire 12-month Binance panel.
  - Across Binance 1-minute stress episodes (zero per-episode recalibration), `upgraded_v2` cuts MaxDD by **52.2%** in March 2024 Vol (`-27.3` $\to$ `-13.1 bps`, flipping return `-2.97` $\to$ `+3.94 bps`) and **56.8%** in the August 2024 Yen Unwind (`-54.0` $\to$ `-23.3 bps`, return `-35.45` $\to$ `-4.69 bps`).
- **9-Month Purged & Embargoed Walk-Forward OOS (`binance_usdm_2024_2025_5m`, 78,624 5m bars)**:
  - `upgraded_v2` earns **`+63.10 bps`** (MaxDD `-40.78 bps`, Annualized Sharpe **`+0.607 ± 0.581`**, Lo Newey-West $p = 0.296$, PSR `0.852`) vs. `naive_2leg` **`+34.20 bps`** (MaxDD `-46.13 bps`, Ann. Sharpe `+0.243 ± 0.579`, $p = 0.674$), with statistically significant OOS tail-risk reduction ($\Delta\text{ES}_{95} = +0.474\text{ bps}\ [+0.383, +0.574]$).
  - **Honest Statistical Disclosure**: After multiple-testing deflation across the $M = 36$ train-only grid (`DSR = 0.289`, bootstrap $P(\Delta\text{SR} > 0) = 85.6\%$), 9 months of OOS data is **not sufficient to claim standalone alpha at 95% confidence**. The defensible, statistically verified contribution is **risk-controlled tail/depeg protection, positive funding carry capture (`-47.9` $\to$ `+19.4 bps`), and cost-regime self-protection**.
- **Fee & Latency Economics**:
  - At maker/VIP fees (`0.0 bps/leg` + spread + impact), `upgraded_v2` earns `+242.7 bps` (`0m` delay, Ann. Sharpe `+1.16`, $p = 0.021$), decaying to `+88.5 bps` (`5m`), `+54.3 bps` (`10m`), and `+9.9 bps` (`25m`).
  - At VIP taker (`2.0 bps/leg`), `upgraded_v2` remains positive (`+12.5 bps`, MaxDD `-29.0 bps`) at 5m delay while `naive_2leg` loses `-142.6 bps`. At retail taker (`4.0 bps/leg`, $\approx 18.5\text{ bps}$ round-trip), `upgraded_v2` **automatically halts (`0` trades, `0.0 bps`)** while `naive_2leg` bleeds `-461.0 bps` (Ann. Sharpe `-2.14`, $p = 3.5 \times 10^{-5}$).
- **Honest Negative Findings**:
  - **Track B 4-Leg FX-Hedged RV** (`BTC` pair minus `ETH` hedge) loses **`-39.34 bps`** over 12 months (`4` trades, $\approx 15.3\text{ bps}$ round-trip across 4 legs): once hedge execution is honestly costed, cross-asset FX hedging is uneconomic at VIP fees.
  - **Layer-3 Self-Excitation (Bar-Unit Hawkes & INGARCH)** converges cleanly (`99.7%` and `98.9%` fit success on 12m 5m) with strictly stationary branching ratios $n_t < 1$, but adds only marginal lift (`+3.8 bps` on 12m, `0.0 bps` on SVB) over simpler Layer-1/2 econometric gating.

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

- **Net return & funding carry**: On 8-hour perpetual settlement bars (`00:00`, `08:00`, `16:00` UTC), positive funding pays shorts from longs, so Short `BTCUSDC` / Long `BTCUSDT` ($q > 0$) earns $\Delta F_t = F_t^{\text{USDC}} - F_t^{\text{USDT}}$. With execution delay $\delta \ge 0$ bars (primary strict benchmark $\delta = 1$ bar) and unit-consistent one-way transaction costs:

$$r_t^{\text{net}} = q_{t-1-\delta}\,r_t^{\text{pair, USD}} + q_{t-1-\delta}\,\Delta F_t - |\Delta q_{t-\delta}|\cdot c_{\text{1-way}}(t)$$

where $c_{\text{1-way}}(t) = 2\cdot(\text{fee}_{\text{leg}} + \text{half\_spread}_{\text{leg}}) + k_{\text{imp}}\,\hat{\sigma}_t\sqrt{Q / \text{ADV}_t}$ (`src/execution_model.py`, scaled by causal sanitized Binance $\pm 1\%$ depth liquidity telemetry when available). **Track B (4-Leg FX-Hedged RV)** explicitly executes and pays costs/funding on all four legs (`BTCUSDC`, `BTCUSDT`, `ETHUSDC`, `ETHUSDT`).

---

## 2. Methodology & Architecture

1. **Causal Adaptive State-Space Decomposition (`src/decomposition.py`)**:
   - Adaptive Kalman filter separates common stablecoin FX $f_{\text{FX}}(t)$ from BTC idiosyncratic basis $\hat{u}_{\text{BTC}}(t)$ with innovation-variance inflation on $>3\sigma$ shocks so genuine depegs are tracked with zero lag.
2. **Three-Layer Causal Regime Gate (`src/regimes.py`)**:
   - **Layer 1 (Depeg Circuit Breaker)**: Zero-lag override to `Risk-Off` (flat) if $|\hat{f}_{\text{FX}}| \ge 50\text{ bps}$ for $\ge 10\text{ min}$ or $|\hat{f}_{\text{FX}}| \ge 100\text{ bps}$ immediately, with `60 min` recovery cooldown below `25 bps`.
   - **Layer 2 (Volatility-CUSUM + 2-State Markov Filter)**: Causal EWMA vol-ratio (`0.5h / 12h`), two-sided variance/mean CUSUM, and causal 2-state Hamilton Markov filter (`P(stress) >= 0.80` enter / `<= 0.35` exit) scaling risk down (`0.5x` max size, `1.75x` entry hurdle) during non-depeg stress.
   - **Layer 3 (Stationary Self-Excitation Diagnostics)**: Properly scaled bar-unit exponential Hawkes MLE (analytic gradient, stationarity $n_t = \alpha/\beta \in [0, 1-\epsilon)$) and discrete `INGARCH(1,1)` count model on $|z_{\text{innov}}| > 2.0$ arrivals, evaluated transparently in ablation.
3. **Carry- & Cost-Aware Hysteresis Control (`src/strategy.py`)**:
   - Estimates causal OU reversion horizon $\hat{\kappa}_t$ (without flipping negative bid-ask bounce $\hat{\rho} < 0$), combines expected basis reversion with expected 8h funding carry $\Delta F_t$, and enforces a **transaction-cost-aware no-trade hysteresis deadband** separating `{Enter, Hold, Flat, Risk-Off}` to eliminate sawtooth rebalancing chatter.
4. **Statistical Rigor (`src/stats.py`, `src/evaluation.py`)**:
   - Autocorrelation-adjusted Lo (2002) Newey-West Sharpe SE and $p$-values, Probabilistic Sharpe Ratio (PSR), Deflated Sharpe Ratio (DSR, Bailey & López de Prado 2014) adjusting for grid trial count $M$, and Politis-Romano stationary block-bootstrap 95% confidence intervals.
   - Strictly train-only (`oos_weight = 0.0`) expanding-window walk-forward with `24h` purge/embargo between train and OOS folds.

---

## 3. Empirical Results

### 3.1 SVB Stablecoin Depeg (Bybit Spot 1m, Mar 2023)

![SVB Depeg Decomposition and Drawdown Control](reports/figures/fig1_svb_depeg_decomposition.png)

### 3.2 Purged & Embargoed 9-Month Walk-Forward Out-of-Sample (`binance_usdm_2024_2025_5m`)

Expanding window (`min_train_months = 3`, `24h` embargo, 9 monthly test folds `2024-06` through `2025-02`, `78,624` OOS 5-minute bars, strictly train-only 36-combination grid):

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

### 3.3 Before-vs-After Benchmark & Stress Episodes (Fixed Config, Zero Recalibration)

Re-evaluating the legacy v1 signal logic (`m_t = p`, `entry_k = 0.5`, `Widen = 0.25` sawtooth) under honest 2-leg tradeable accounting with 1-bar delay exposes why the original v1 backtest was illusory:

| Dataset | `00_legacy_v1_honest` | `01_naive_2leg` | `05_upgraded_v2` | Key Risk / Economic Delta |
|---|---|---|---|---|
| `binance_usdm_2024_2025_5m` (12m, 5m) | `-9,999.9 bps` (`14,681` trades) | `+20.49 bps`, SR `+0.11`, DD `-53.5`, fund `-47.9` | `+12.28 bps`, SR `+0.08`, **DD `-46.8`**, **fund `+19.4`** | `+67.3 bps` funding swing; $\Delta\text{ES}_{95} = +0.141\ [+0.074, +0.210]$; `0` false depegs |
| `bybit_svb_depeg_2023_1m` (6d, 1m) | `-4,379.9 bps` (`581` trades) | `-88.33 bps`, **DD `-1,381.7`**, ES95 `-18.56` | **`-32.72 bps`**, **DD `-32.7`**, ES95 `-0.01` (`1` trade) | **97.6% MaxDD cut** ($\Delta\text{DD} +1,349\ [+401, +1,981]$; $\Delta\text{ES}_{95} +18.56$) |
| `binance_march_vol_2024_1m` (6d, 1m) | `-7,022.0 bps` (`1,344` trades) | `-2.97 bps`, SR `-0.38`, DD `-27.3` (`6` trades) | **`+3.94 bps`**, **SR `+0.63`**, **DD `-13.1`** (`3` trades) | Positive net PnL; **52.2% MaxDD cut**; $\Delta\text{ES}_{95} +0.218\ [+0.063, +0.386]$ |
| `binance_yen_unwind_2024_1m` (7d, 1m) | `-6,833.3 bps` (`1,149` trades) | `-35.45 bps`, SR `-3.97`, DD `-54.0` (`6` trades) | **`-4.69 bps`**, **SR `-0.58`**, **DD `-23.3`** (`4` trades) | **56.8% MaxDD cut**; $\Delta\text{SR} +3.39$ ($P > 0 = 87.7\%$) |

### 3.4 Component Ablation Ladder (12-Month Binance USD-M 5m, 1-Bar Delay)

| Variant | Cum Ret (bps) | Gross (bps) | Funding (bps) | Costs (bps) | MaxDD (bps) | Ann. Sharpe | Trades | Turnover |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `00_legacy_v1_honest` | `-9,999.95` | `+1,826.4` | `+93.1` | `123,089.2` | `-9,999.95` | `-207.78` | `14,681` | `37,224.0` |
| `01_naive_2leg` | `+20.49` | `+362.5` | `-47.9` | `292.1` | `-53.47` | `+0.112` | `41` | `82.0` |
| `02_plus_depeg_gate` | `+20.49` | `+362.5` | `-47.9` | `292.1` | `-53.47` | `+0.112` | `41` | `82.0` |
| `03_plus_kalman_basis` | `+15.79` | `+327.9` | `-47.2` | `262.8` | `-53.18` | `+0.088` | `37` | `74.0` |
| `04_plus_cost_carry_deadband` | `-11.77` | `+352.8` | `+9.1` | `371.9` | `-62.72` | `-0.054` | `59` | `111.7` |
| `05_upgraded_v2` (+ Vol/Markov) | `+12.28` | `+315.6` | **`+19.4`** | `321.1` | **`-46.77`** | `+0.077` | `52` | `97.7` |
| `06_plus_ingarch_hawkes` | `+16.09` | `+320.0` | `+18.8` | `321.0` | `-46.77` | `+0.098` | `52` | `97.7` |
| `07_hedged_4leg_rv` (Track B) | `-39.34` | `+14.1` | `+7.8` | `61.1` | `-48.63` | `-0.751` | `4` | `8.0` |

![Ablation Ladder and Stress Episodes](reports/figures/fig3_ablation_and_stress.png)

### 3.5 Fee & Latency Capacity Surface (12-Month Binance USD-M 5m)

| Fee Tier (bps/leg/side) | `v2` 0m Delay | `v2` 5m (1-bar) | `v2` 10m (2-bar) | `v2` 25m (5-bar) | `naive` 5m (1-bar) | `v2` Trades (5m) |
|---|---:|---:|---:|---:|---:|---:|
| `0.0` (Maker + spread + $\sqrt{\text{impact}}$) | **`+242.7 bps`** (SR `+1.16`, $p=0.021$) | `+88.5 bps` | `+54.3 bps` | `+9.9 bps` | `+186.3 bps` | `172` |
| `0.5` | `+66.8 bps` | `-32.9 bps` | `-67.7 bps` | `-103.8 bps` | `+103.0 bps` | `92` |
| `1.0` (VIP Hybrid) | `+76.2 bps` | `+12.3 bps` | `-17.1 bps` | `-40.8 bps` | `+20.5 bps` | `52` |
| `2.0` (VIP Taker) | `+43.5 bps` | **`+12.5 bps`** (DD `-29.0`) | `+9.9 bps` | `+1.0 bps` | **`-142.6 bps`** | `15` |
| `4.0` (Retail Taker, ~18.5 bps RT) | `0.0 bps` | **`0.0 bps`** (self-protected) | `0.0 bps` | `0.0 bps` | **`-461.0 bps`** (SR `-2.14`) | **`0`** |

![Fee Capacity Frontier and Latency Decay](reports/figures/fig4_fee_latency_capacity.png)

### 3.6 Regime & Self-Excitation Diagnostics (August 2024 Yen Unwind, 1m)

Bar-unit exponential Hawkes MLE converges on **85.7%** of rolling windows on Yen Unwind (`99.7%` on the 12m panel) with strictly stationary $n_t \le 0.564$, remaining below the `0.65` widen threshold while Layer-2 EWMA vol-ratio and Markov stress gating cleanly throttle risk without sawtooth position chatter (`4` trades, `7.0` turnover vs. `3,071` in legacy v1):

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

Downloads public historical trade klines, 8-hour funding rates, spot `USDCUSDT` klines, and $\pm 1\%$ depth telemetry from `data.binance.vision` and Bybit v5 API, runs the full study (12m Binance 5m + three 1m stress episodes + 9-month purged walk-forward + fee/latency grid), and regenerates all tables and figures:

```bash
python3 -m src.fetch_study_data
python3 -m src.pipeline --study --config configs/config.yaml --output-dir reports/tables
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
│   ├── evaluation.py                     # Ablation ladder, purged walk-forward, fee/latency sensitivity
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
