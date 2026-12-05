# Illiquid Asset Valuation & Uncertainty Calibration

Production-ready fixed-income valuation and uncertainty calibration engine built for the **Yubi Engineering Campus Challenge (Problem 2)**.

Instead of predicting bond prices directly, the engine models **credit spread (bps over the sovereign G-Sec zero curve)**, calibrates asymmetric spread intervals via **Scaled Conformalized Quantile Regression (CQR)**, and maps calibrated spreads through an exact deterministic fixed-income cash-flow pricer.

## Architecture Flow

```text
+-------------------+     +---------------------------+     +------------------------------+
| Sovereign G-Sec   | --> | Nelson-Siegel-Svensson    |     | Historical Trade Tape        |
| Yield Curve Pts   |     | (NSS) Zero Curve Fitter   |     | (Strict Causal t < t_val)    |
+-------------------+     +-------------+-------------+     +--------------+---------------+
                                        |                                  |
                                        | r_sov(T)                         v
                                        |                   +------------------------------+
                                        |                   | Vectorised Matrix Pricer     |
                                        |                   | Similarity + MAD Clipping    |
                                        |                   | -> comp_spread, n_eff, stale |
                                        |                   +--------------+---------------+
                                        |                                  |
                                        |                                  v
                                        |                   +------------------------------+
                                        |                   | Hybrid LightGBM Quantiles    |
                                        |                   | (q = 0.05, 0.25, 0.50..0.95) |
                                        |                   +--------------+---------------+
                                        |                                  |
                                        |                                  v
                                        |                   +------------------------------+
                                        |                   | Scaled CQR Calibrator        |
                                        |                   | sigma_liq(stale, n_eff)      |
                                        |                   | -> Non-Crossing Spreads >= 0 |
                                        |                   +--------------+---------------+
                                        |                                  |
                                        +----------------+-----------------+
                                                         |
                                                         v
                                        +----------------------------------+
                                        | Exact Deterministic Cash-Flow    |
                                        | Pricer (ACT/365F, ACT/ACT, 30/360|
                                        | -> Clean/Dirty Px, AI, Dur, DV01 |
                                        | -> Monotonic Price Intervals     |
                                        +----------------------------------+
```

## Quickstart

### 1. Local Setup & Benchmark Run
```bash
make setup
make run
```
This runs the full train, calibration, evaluation, stress-test, and profiling pipeline in ~5.2 seconds and generates:
- [artifacts/benchmark_report.json](file:///Users/yashrajshishodia/Desktop/yubi/artifacts/benchmark_report.json)
- [artifacts/valuation_dashboard.html](file:///Users/yashrajshishodia/Desktop/yubi/artifacts/valuation_dashboard.html) (self-contained interactive HTML report with zero external CDN calls)

### 2. Docker Execution
```bash
docker build -t yubi-valuation . && docker run --rm yubi-valuation
```

### 3. Score Unseen External Instruments
```bash
python -m src.cli --mode score --input-file samples/unseen_bonds.csv --output-file artifacts/unseen_predictions.json
```

### 4. Run Automated Test Suite
```bash
make test
# or: pytest -v
```

## Verified Mathematical & Systems Invariants
- **Par Pricing & Accounting Identity:** Coupon == Yield on coupon date yields `Clean Price == Face Value` within `1e-6`; `Dirty Price == Clean Price + Accrued Interest` across `ACT/365F`, `ACT/ACT`, and `30/360`.
- **No-Arbitrage Monotonicity:** Spread quantiles are strictly non-negative (`>= 0`) and nested (`95 >= 90 >= 80 >= 50`), mapping monotonically into reversed price bounds (`P_low <= P_mid <= P_high`).
- **Epistemic Staleness Monotonicity:** Increasing `days_stale` or lowering `n_eff` strictly widens spread intervals and lowers the 0–100 confidence score.
- **Temporal Causality & Outlier Resilience:** Strict `trade_date < valuation_date` filtering and MAD clipping reject `+500 bps` fat-finger trades without corrupting valuation anchors.
- **Thread-Safe Determinism:** 8-thread concurrent scoring produces bit-exact outputs identical to single-threaded execution (`p99 = 1.541 ms`, `1,220.1 bonds/s` batch).
