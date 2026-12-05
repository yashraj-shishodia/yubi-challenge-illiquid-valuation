**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
**Candidate Name:** Yashraj Shishodia
**Institution & Roll Identifier:** Vellore Institute of Technology | 23BCE10491
**GitHub Repository Link:** https://github.com/yashraj-shishodia/yubi-challenge-illiquid-valuation
**Target Commit Hash:** 4743759820237c80da6776fdaabc3e01f5ee3a57

## 1. Problem Definition
Illiquid Indian corporate bonds often trade 60–180 days apart, causing stale valuations, cold-start blind spots, and skewed averages from fat-finger prints. Predicting bond prices directly violates no-arbitrage bounds under rate shifts and conflates coupon math with credit risk. We model **credit spread (bps over sovereign G-Sec zero curve)**, calibrate multi-horizon intervals under staleness, and map spreads via an exact deterministic pricer.

## 2. Solution Approach with Use Case
**User Flow:** (1) Fit a sovereign G-Sec zero curve via Nelson-Siegel-Svensson (NSS). (2) For a bond and valuation date, retrieve causally prior comparable trades (`trade_date < valuation_date`), reject `+500 bps` fat-finger spikes via MAD clipping, and compute similarity-weighted `comp_spread`, `comp_dispersion`, `n_eff`, and `days_stale`. (3) Combine comparable anchors and bond fundamentals in LightGBM quantile regressors (`q = 0.05..0.95`). (4) Calibrate intervals using Scaled Conformalized Quantile Regression (CQR). (5) Price point and bound spreads deterministically into clean/dirty prices, accrued interest, Modified Duration, Convexity, and DV01.

**Trade-Off:** Anchoring LightGBM on comparable features instead of issuer IDs trades minor in-sample fit on frequent issuers for immediate cold-start generalization and outlier immunity.

## 3. User Interface Design
- **Static Dashboard (`artifacts/valuation_dashboard.html`):** Zero-CDN HTML/CSS/SVG/JS report with KPIs, an SVG reliability curve (Raw vs. Scaled CQR), stress-slice tables, and a searchable ledger showing point prices, 90% intervals, 0–100 confidence, and aleatoric/epistemic bars.
- **CLI (`src/cli.py`):** `--mode benchmark` runs evaluation and generates JSON/HTML artifacts; `--mode score --input-file samples/unseen_bonds.csv` outputs validated `ValuationOutput` JSON and tabular marks.

## 4. System Architecture & Technical Approach
- **NSS Curve (`src/curve.py`):** 2D `(tau1, tau2)` ridge-OLS initialization with bounded `L-BFGS-B` ensures convergence on normal, flat, and inverted curves.
- **Deterministic Pricer (`src/pricer.py`):** Exact `ACT/365F`, `ACT/ACT`, and `30/360` schedules, zero-coupon semi-annual discounting, accrued interest, and analytical Duration, Convexity, and DV01.
- **Comparable Matrix (`src/comparables.py`):** Contiguous read-only NumPy arrays score rating, `log1p` tenor, sector/seniority, and `exp(-0.025 * days_stale)` weights with `3.5 * MAD` outlier rejection.
- **Quantiles & Scaled CQR (`src/model.py`, `src/calibration.py`):** Five `n_jobs=1` LightGBM quantile boosters produce asymmetric scales `(h_lo, h_hi)` scaled by `sigma_liq(x) = 1 + 0.15 * log1p(days_stale) + 0.45 / sqrt(1 + n_eff)` on a held-out calibration split (`N=1,209`), decomposing aleatoric (`sigma_liq=1`) vs. epistemic (`sigma_liq-1`) width.

## 5. Invariants, Concurrency & Edge Conditions
- **Pricing:** `Dirty == Clean + AI` (`<1e-9`), par pricing when `coupon == yield` (`<1e-6`), pull-to-par as `T -> 0`, and `+1bp` yield shifts matching DV01 (`<1e-4`).
- **Calibration:** Spreads `>= 0`, nested intervals (`95 >= 90 >= 80 >= 50`), monotonic price reversal (`P_low <= P_mid <= P_high`), and strict widening as `days_stale` rises or `n_eff` drops.
- **Resilience & Concurrency:** Zero future/self trade leakage, MAD rejection of 10% `+500 bps` outliers, zero-NaN execution on cold-start/zero-coupon/inverted-curve/`+300 bps` shocks, and bit-exact determinism across 8 `ThreadPoolExecutor` threads.

## 6. Empirical Benchmarks & Performance Metrics
Evaluated on seeded Indian corporate bond simulation (`seed=42`, `6,361` trades, `278` outliers, `Train=2,981`, `Cal=1,209`, `Test=1,324`) on Apple Silicon (Python 3.9.6, 8 threads):
- **Point Accuracy:** Hybrid LightGBM+CQR achieves **16.50 bps** Spread MAE (**22.97 bps** RMSE, **0.742** Price MAE) vs. Ridge (**19.37 bps**, **0.895**) and Rating-Tenor Matrix (**27.75 bps**, **1.293**).
- **Calibration:** Scaled CQR hits **51.1% / 78.7% / 88.7% / 94.0%** empirical coverage (nominal 50/80/90/95%), cutting MCE from **7.75%** (Raw) to **1.16%** and Winkler-90 from **112.81** to **112.46 bps** (`91.61 bps` width).
- **Stress Slices:** Liquid `<=15d` (`N=875`, MAE `13.15`, Cov90 `88.1%`, Conf `61.5`), Stale `>60d` (`N=113`, MAE `29.66`, Cov90 `93.8%`, Conf `30.2`), Cold-Start (`N=36`, MAE `29.52`, Cov90 `91.7%`, Conf `32.3`), and `+200 bps` Shock (Price MAE `0.635`, `0.0000 bps` spread drift).
- **Systems:** Latency **0.742 / 1.484 / 1.541 ms** (p50/p95/p99), **1,220.1 bonds/s** batch, **971.3 bonds/s** 8-thread, **198.9 MB** peak RAM, **5.20 s** total runtime; **30/30 pytest** pass.

## 7. Trade-Off Analysis & Scalability Limits
Five independent LightGBM boosters deliver sub-2ms inference without neural training overhead, but `O(N_trades)` comparable scans bottleneck at `10x` scale (`>60k` trades/day or `>10k` bonds/sec). Remediation: pre-index trades in rating-tenor spatial buckets (`O(log N)` lookup) and batch `predict_quantiles` vectorized across portfolios.

## 8. AI Assistance Audit Log (Mandatory)
Built with **Antigravity + Gemini**. **Concrete Defect Fixed:** Additive Scaled CQR (`q_hat +/- Q * sigma_liq`) risked negative `Q` on locally over-covered splits, breaking staleness monotonicity; refactoring to multiplicative normalized residual scores around `q50` enforced positive ordered multipliers (`0.3232 < 0.7047 < 1.0006 < 1.2842`). Verification also surfaced macOS `libomp` linking for LightGBM (`libgomp1` in Docker), spurious Accelerate BLAS `matmul` FPE warnings in Ridge, and stale Winkler over-penalization at `(0.22, 0.65)`, resolved by tuning `(gamma=0.15, eta=0.45)`.
