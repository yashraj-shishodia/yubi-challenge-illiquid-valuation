"""Benchmarking, calibration metrics, stress slices, and systems profiling."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
import json
from pathlib import Path
import resource
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple
import numpy as np

from src.calibration import IlliquidValuationEngine, NOMINAL_LEVELS, ScaledCQRCalibrator
from src.comparables import ComparableMatrixPricer
from src.data_generator import SimulatedMarketDataset, ValuationObservation, generate_market_dataset
from src.model import HybridSpreadModel, build_feature_matrix
from src.pricer import price_from_spread, year_fraction
from src.schemas import RATING_TO_INT, ValuationOutput


def _peak_rss_mb() -> float:
    """Return current process peak RSS in megabytes across macOS and Linux."""
    rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def _pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    """Compute mean quantile pinball loss."""
    diff = y_true - y_pred
    return float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))


def _winkler_score(
    y_true: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    alpha: float = 0.10,
) -> float:
    """Compute mean Winkler interval score (lower is better)."""
    width = hi - lo
    below = np.maximum(lo - y_true, 0.0)
    above = np.maximum(y_true - hi, 0.0)
    return float(np.mean(width + (2.0 / alpha) * (below + above)))


def _rating_tenor_baseline(
    train_obs: Sequence[ValuationObservation],
    test_obs: Sequence[ValuationObservation],
) -> np.ndarray:
    """Fit simple rating x tenor-bucket matrix baseline and predict test spreads."""
    buckets: Dict[Tuple[int, int], List[float]] = {}
    for obs in train_obs:
        r_idx = RATING_TO_INT[obs.bond.rating]
        ten = year_fraction(obs.valuation_date, obs.bond.maturity_date, obs.bond.day_count)
        t_bucket = 0 if ten < 3.0 else (1 if ten < 7.0 else 2)
        buckets.setdefault((r_idx, t_bucket), []).append(obs.true_spread_bps)

    global_mean = float(np.mean([o.true_spread_bps for o in train_obs])) if train_obs else 0.0
    rating_means: Dict[int, float] = {}
    for r_idx in range(10):
        vals = [v for (r, _), arr in buckets.items() if r == r_idx for v in arr]
        rating_means[r_idx] = float(np.mean(vals)) if vals else global_mean

    preds = np.empty(len(test_obs), dtype=np.float64)
    for i, obs in enumerate(test_obs):
        r_idx = RATING_TO_INT[obs.bond.rating]
        ten = year_fraction(obs.valuation_date, obs.bond.maturity_date, obs.bond.day_count)
        t_bucket = 0 if ten < 3.0 else (1 if ten < 7.0 else 2)
        vals = buckets.get((r_idx, t_bucket))
        preds[i] = float(np.mean(vals)) if vals else rating_means[r_idx]
    return preds


def _raw_quantile_intervals(raw_q: np.ndarray) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Derive uncalibrated 50/80/90/95% spread intervals from 5 raw LightGBM quantiles."""
    q05, q25, q50, q75, q95 = (raw_q[:, i] for i in range(5))
    q10 = 0.75 * q05 + 0.25 * q25
    q90 = 0.25 * q75 + 0.75 * q95
    q025 = np.maximum(q05 - 0.25 * (q50 - q05), 0.0)
    q975 = q95 + 0.25 * (q95 - q50)
    return {
        "50": (np.maximum(q25, 0.0), q75),
        "80": (np.maximum(q10, 0.0), q90),
        "90": (np.maximum(q05, 0.0), q95),
        "95": (q025, q975),
    }


def _calibration_metrics(
    y_true: np.ndarray,
    intervals: Dict[str, Tuple[np.ndarray, np.ndarray]],
    q50: np.ndarray,
) -> Dict[str, Any]:
    """Compute empirical coverage, MCE, pinball loss, Winkler score, and width."""
    coverage: Dict[str, float] = {}
    cal_errors: List[float] = []
    pinball_terms: List[float] = [_pinball_loss(y_true, q50, 0.50)]

    for key, nominal in NOMINAL_LEVELS:
        lo, hi = intervals[key]
        emp = float(np.mean((y_true >= lo) & (y_true <= hi)))
        coverage[key] = round(emp, 4)
        cal_errors.append(abs(emp - nominal))
        alpha_half = 0.5 * (1.0 - nominal)
        pinball_terms.append(_pinball_loss(y_true, lo, alpha_half))
        pinball_terms.append(_pinball_loss(y_true, hi, 1.0 - alpha_half))

    lo90, hi90 = intervals["90"]
    return {
        "coverage": coverage,
        "mce": round(float(np.mean(cal_errors)), 4),
        "pinball_loss_bps": round(float(np.mean(pinball_terms)), 3),
        "winkler_90_bps": round(_winkler_score(y_true, lo90, hi90, alpha=0.10), 2),
        "mean_width_90_bps": round(float(np.mean(hi90 - lo90)), 2),
    }


@dataclass
class TrainedArtifacts:
    """Container holding trained engine components and simulation dataset."""

    dataset: SimulatedMarketDataset
    comparables: ComparableMatrixPricer
    model: HybridSpreadModel
    calibrator: ScaledCQRCalibrator
    engine: IlliquidValuationEngine


def train_and_calibrate_engine(seed: int = 42) -> TrainedArtifacts:
    """Generate market data and train + calibrate the full valuation engine."""
    dataset = generate_market_dataset(seed=seed)
    comparables = ComparableMatrixPricer(dataset.historical_trades)

    x_train, _, _, _, _ = build_feature_matrix(
        bonds=[o.bond for o in dataset.train_obs],
        valuation_dates=[o.valuation_date for o in dataset.train_obs],
        pricer_comps=comparables,
        exclude_same_bond=True,
    )
    y_train = np.array([o.true_spread_bps for o in dataset.train_obs], dtype=np.float64)

    model = HybridSpreadModel(random_state=seed).fit(x_train, y_train)

    x_cal, _, _, n_eff_cal, days_stale_cal = build_feature_matrix(
        bonds=[o.bond for o in dataset.cal_obs],
        valuation_dates=[o.valuation_date for o in dataset.cal_obs],
        pricer_comps=comparables,
        exclude_same_bond=True,
    )
    y_cal = np.array([o.true_spread_bps for o in dataset.cal_obs], dtype=np.float64)
    raw_q_cal = model.predict_quantiles(x_cal)

    calibrator = ScaledCQRCalibrator(gamma=0.15, eta=0.45).fit(
        raw_quantiles_cal=raw_q_cal,
        y_cal_bps=y_cal,
        days_stale_cal=days_stale_cal,
        n_eff_cal=n_eff_cal,
    )
    engine = IlliquidValuationEngine(comparables=comparables, model=model, calibrator=calibrator)
    return TrainedArtifacts(
        dataset=dataset,
        comparables=comparables,
        model=model,
        calibrator=calibrator,
        engine=engine,
    )


def _slice_summary(
    name: str,
    indices: List[int],
    y_true: np.ndarray,
    outputs: Sequence[ValuationOutput],
) -> Dict[str, Any]:
    """Compute spread accuracy and 90% coverage summary for a stress slice."""
    if not indices:
        return {
            "slice": name,
            "count": 0,
            "spread_mae_bps": 0.0,
            "coverage_90": 0.0,
            "mean_width_90_bps": 0.0,
            "mean_confidence": 0.0,
        }
    idx = np.array(indices, dtype=np.int64)
    y_sub = y_true[idx]
    preds = np.array([outputs[i].credit_spread_bps for i in indices], dtype=np.float64)
    lo90 = np.array([outputs[i].spread_intervals_bps["90"].low for i in indices], dtype=np.float64)
    hi90 = np.array([outputs[i].spread_intervals_bps["90"].high for i in indices], dtype=np.float64)
    confs = np.array([outputs[i].confidence_score for i in indices], dtype=np.float64)

    return {
        "slice": name,
        "count": int(len(indices)),
        "spread_mae_bps": round(float(np.mean(np.abs(preds - y_sub))), 2),
        "coverage_90": round(float(np.mean((y_sub >= lo90) & (y_sub <= hi90))), 4),
        "mean_width_90_bps": round(float(np.mean(hi90 - lo90)), 2),
        "mean_confidence": round(float(np.mean(confs)), 1),
    }


def run_full_benchmark(
    seed: int = 42,
    output_json: Path = Path("artifacts/benchmark_report.json"),
) -> Tuple[Dict[str, Any], List[ValuationOutput], Dict[str, Dict[str, Any]]]:
    """Run full train/calibrate/evaluate/stress/latency benchmark and persist report."""
    t_total_start = time.perf_counter()

    trained = train_and_calibrate_engine(seed=seed)
    ds = trained.dataset
    test_obs = ds.test_obs
    test_bonds = [o.bond for o in test_obs]
    test_dates = [o.valuation_date for o in test_obs]
    y_test = np.array([o.true_spread_bps for o in test_obs], dtype=np.float64)
    p_true = np.array([o.true_clean_price for o in test_obs], dtype=np.float64)

    # 1. Baseline vs. Hybrid model predictions on test split
    x_test, _, _, n_eff_test, days_stale_test = build_feature_matrix(
        bonds=test_bonds,
        valuation_dates=test_dates,
        pricer_comps=trained.comparables,
        exclude_same_bond=True,
    )
    raw_q_test = trained.model.predict_quantiles(x_test)
    ridge_preds = trained.model.predict_ridge(x_test)
    matrix_preds = _rating_tenor_baseline(ds.train_obs, test_obs)

    # End-to-end ValuationOutput objects (using each obs valuation date and curve)
    outputs: List[ValuationOutput] = []
    for obs in test_obs:
        day_offset = (obs.valuation_date - ds.start_date).days
        obs_curve = ds.curve.shock(0.15 * (day_offset - 360))
        outputs.append(
            trained.engine.value_bond(
                bond=obs.bond,
                valuation_date=obs.valuation_date,
                curve=obs_curve,
                exclude_same_bond=True,
            )
        )

    cqr_spreads = np.array([o.credit_spread_bps for o in outputs], dtype=np.float64)
    cqr_prices = np.array([o.clean_price for o in outputs], dtype=np.float64)

    # Price MAE for baseline models via deterministic pricer
    matrix_prices = np.empty(len(test_obs), dtype=np.float64)
    ridge_prices = np.empty(len(test_obs), dtype=np.float64)
    for i, obs in enumerate(test_obs):
        day_offset = (obs.valuation_date - ds.start_date).days
        obs_curve = ds.curve.shock(0.15 * (day_offset - 360))
        pm, _ = price_from_spread(obs.bond, obs.valuation_date, obs_curve, float(matrix_preds[i]))
        pr, _ = price_from_spread(obs.bond, obs.valuation_date, obs_curve, float(ridge_preds[i]))
        matrix_prices[i] = pm.clean_price
        ridge_prices[i] = pr.clean_price

    point_accuracy = {
        "rating_tenor_matrix": {
            "spread_mae_bps": round(float(np.mean(np.abs(matrix_preds - y_test))), 2),
            "spread_rmse_bps": round(float(np.sqrt(np.mean((matrix_preds - y_test) ** 2))), 2),
            "price_mae": round(float(np.mean(np.abs(matrix_prices - p_true))), 3),
        },
        "ridge_baseline": {
            "spread_mae_bps": round(float(np.mean(np.abs(ridge_preds - y_test))), 2),
            "spread_rmse_bps": round(float(np.sqrt(np.mean((ridge_preds - y_test) ** 2))), 2),
            "price_mae": round(float(np.mean(np.abs(ridge_prices - p_true))), 3),
        },
        "hybrid_lgbm_cqr": {
            "spread_mae_bps": round(float(np.mean(np.abs(cqr_spreads - y_test))), 2),
            "spread_rmse_bps": round(float(np.sqrt(np.mean((cqr_spreads - y_test) ** 2))), 2),
            "price_mae": round(float(np.mean(np.abs(cqr_prices - p_true))), 3),
        },
    }

    # 2. Calibration quality: Raw Uncalibrated vs Scaled CQR
    raw_intervals = _raw_quantile_intervals(raw_q_test)
    raw_cal_metrics = _calibration_metrics(y_test, raw_intervals, raw_q_test[:, 2])

    cqr_intervals: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for key, _ in NOMINAL_LEVELS:
        lo_arr = np.array([o.spread_intervals_bps[key].low for o in outputs], dtype=np.float64)
        hi_arr = np.array([o.spread_intervals_bps[key].high for o in outputs], dtype=np.float64)
        cqr_intervals[key] = (lo_arr, hi_arr)
    cqr_cal_metrics = _calibration_metrics(y_test, cqr_intervals, cqr_spreads)

    # 3. Stress slices
    liquid_idx = [i for i, o in enumerate(outputs) if o.uncertainty.days_stale <= 15.0]
    stale_idx = [i for i, o in enumerate(outputs) if o.uncertainty.days_stale > 60.0]
    cold_idx = [i for i, obs in enumerate(test_obs) if obs.is_cold_start]

    # +200bps Macro Rate Shock stress test
    shocked_outputs: List[ValuationOutput] = []
    shocked_true_prices = np.empty(len(test_obs), dtype=np.float64)
    for i, obs in enumerate(test_obs):
        day_offset = (obs.valuation_date - ds.start_date).days
        shocked_curve = ds.curve.shock(0.15 * (day_offset - 360) + 200.0)
        shocked_outputs.append(
            trained.engine.value_bond(
                bond=obs.bond,
                valuation_date=obs.valuation_date,
                curve=shocked_curve,
                exclude_same_bond=True,
            )
        )
        p_sh_true, _ = price_from_spread(
            obs.bond, obs.valuation_date, shocked_curve, obs.true_spread_bps
        )
        shocked_true_prices[i] = p_sh_true.clean_price

    shocked_pred_prices = np.array([o.clean_price for o in shocked_outputs], dtype=np.float64)
    shocked_lo90_p = np.array([o.price_intervals["90"].low for o in shocked_outputs], dtype=np.float64)
    shocked_hi90_p = np.array([o.price_intervals["90"].high for o in shocked_outputs], dtype=np.float64)
    mean_price_drop = float(np.mean(shocked_pred_prices - cqr_prices))
    shock_cov_90 = float(
        np.mean((shocked_true_prices >= shocked_lo90_p) & (shocked_true_prices <= shocked_hi90_p))
    )
    max_spread_drift = float(
        np.max(
            np.abs(
                np.array([o.credit_spread_bps for o in shocked_outputs]) - cqr_spreads
            )
        )
    )

    stress_slices = {
        "liquid_le_15d": _slice_summary("Liquid (<=15d)", liquid_idx, y_test, outputs),
        "deeply_stale_gt_60d": _slice_summary("Deeply Stale (>60d)", stale_idx, y_test, outputs),
        "cold_start_issuers": _slice_summary("Cold-Start Issuers", cold_idx, y_test, outputs),
        "macro_rate_shock_plus_200bps": {
            "slice": "+200bps Rate Shock",
            "count": len(test_obs),
            "spread_drift_bps": round(max_spread_drift, 6),
            "mean_price_change": round(mean_price_drop, 3),
            "shocked_price_mae": round(float(np.mean(np.abs(shocked_pred_prices - shocked_true_prices))), 3),
            "shocked_price_coverage_90": round(shock_cov_90, 4),
        },
    }

    # 4. Systems performance profiling
    sample_n = min(200, len(test_bonds))
    single_latencies_ms: List[float] = []
    val_dt = ds.valuation_date
    for i in range(sample_n):
        b = test_bonds[i]
        t0 = time.perf_counter()
        trained.engine.value_bond(b, val_dt, ds.curve, exclude_same_bond=True)
        single_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    lat_arr = np.array(single_latencies_ms, dtype=np.float64)

    batch_bonds = (test_bonds * ((600 // max(len(test_bonds), 1)) + 1))[:600]
    t_batch0 = time.perf_counter()
    trained.engine.value_batch(batch_bonds, val_dt, ds.curve, exclude_same_bond=True)
    batch_elapsed = max(time.perf_counter() - t_batch0, 1e-9)
    batch_throughput = len(batch_bonds) / batch_elapsed

    t_conc0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(
            pool.map(
                lambda b: trained.engine.value_bond(b, val_dt, ds.curve, exclude_same_bond=True),
                batch_bonds,
            )
        )
    conc_elapsed = max(time.perf_counter() - t_conc0, 1e-9)
    conc_throughput = len(batch_bonds) / conc_elapsed

    total_runtime_sec = time.perf_counter() - t_total_start
    peak_ram_mb = _peak_rss_mb()

    systems_perf = {
        "latency_p50_ms": round(float(np.percentile(lat_arr, 50)), 3),
        "latency_p95_ms": round(float(np.percentile(lat_arr, 95)), 3),
        "latency_p99_ms": round(float(np.percentile(lat_arr, 99)), 3),
        "batch_throughput_bonds_per_sec": round(float(batch_throughput), 1),
        "concurrent_8t_throughput_bonds_per_sec": round(float(conc_throughput), 1),
        "peak_ram_mb": round(float(peak_ram_mb), 1),
        "total_runtime_sec": round(float(total_runtime_sec), 2),
    }

    report: Dict[str, Any] = {
        "metadata": {
            "seed": seed,
            "valuation_date": ds.valuation_date.isoformat(),
            "n_historical_trades": len(ds.historical_trades),
            "n_clean_trades": ds.clean_trade_count,
            "n_outlier_trades": ds.outlier_trade_count,
            "n_train": len(ds.train_obs),
            "n_calibration": len(ds.cal_obs),
            "n_test": len(ds.test_obs),
            "cqr_gamma": trained.calibrator.gamma,
            "cqr_eta": trained.calibrator.eta,
            "cqr_multipliers": {k: round(v, 4) for k, v in trained.calibrator.multipliers.items()},
        },
        "point_accuracy": point_accuracy,
        "calibration_comparison": {
            "raw_uncalibrated": raw_cal_metrics,
            "scaled_cqr": cqr_cal_metrics,
        },
        "stress_slices": stress_slices,
        "systems_performance": systems_perf,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    bond_meta = {
        obs.bond.bond_id: {
            "rating": obs.bond.rating,
            "sector": obs.bond.sector,
            "seniority": obs.bond.seniority,
            "is_cold_start": obs.is_cold_start,
        }
        for obs in test_obs
    }
    return report, outputs, bond_meta


def print_benchmark_summary(report: Dict[str, Any]) -> None:
    """Print a clean, readable benchmark summary table to stdout."""
    meta = report["metadata"]
    pa = report["point_accuracy"]
    cal = report["calibration_comparison"]
    raw = cal["raw_uncalibrated"]
    cqr = cal["scaled_cqr"]
    stress = report["stress_slices"]
    sys_p = report["systems_performance"]

    print("\n" + "=" * 78)
    print("YUBI ILLIQUID ASSET VALUATION & SCALED CQR BENCHMARK REPORT")
    print("=" * 78)
    print(
        f"Dataset: {meta['n_historical_trades']} trades "
        f"({meta['n_outlier_trades']} outliers) | "
        f"Train={meta['n_train']} Cal={meta['n_calibration']} Test={meta['n_test']}"
    )

    print("\n--- Point Accuracy (Test Split) ---")
    print(f"{'Model':<26} {'Spread MAE (bps)':>16} {'Spread RMSE (bps)':>18} {'Price MAE':>12}")
    for key, label in (
        ("rating_tenor_matrix", "Rating-Tenor Matrix"),
        ("ridge_baseline", "Ridge Baseline"),
        ("hybrid_lgbm_cqr", "Hybrid LightGBM + CQR"),
    ):
        row = pa[key]
        print(
            f"{label:<26} {row['spread_mae_bps']:>16.2f} "
            f"{row['spread_rmse_bps']:>18.2f} {row['price_mae']:>12.3f}"
        )

    print("\n--- Uncertainty Calibration (Raw Quantiles vs. Scaled CQR) ---")
    print(
        f"{'Method':<22} {'50%':>7} {'80%':>7} {'90%':>7} {'95%':>7} "
        f"{'MCE':>7} {'Pinball':>9} {'Winkler90':>10} {'Width90':>9}"
    )
    for key, label in (("raw_uncalibrated", "Raw Quantiles"), ("scaled_cqr", "Scaled CQR")):
        m = cal[key]
        cov = m["coverage"]
        print(
            f"{label:<22} {cov['50']*100:>6.1f}% {cov['80']*100:>6.1f}% "
            f"{cov['90']*100:>6.1f}% {cov['95']*100:>6.1f}% "
            f"{m['mce']*100:>6.2f}% {m['pinball_loss_bps']:>9.3f} "
            f"{m['winkler_90_bps']:>10.2f} {m['mean_width_90_bps']:>9.2f}"
        )

    print("\n--- Stress Slices (Scaled CQR) ---")
    print(f"{'Slice':<24} {'N':>6} {'Spread MAE':>12} {'Cov 90%':>10} {'Width90':>10} {'Conf':>8}")
    for key in ("liquid_le_15d", "deeply_stale_gt_60d", "cold_start_issuers"):
        s = stress[key]
        print(
            f"{s['slice']:<24} {s['count']:>6d} {s['spread_mae_bps']:>12.2f} "
            f"{s['coverage_90']*100:>9.1f}% {s['mean_width_90_bps']:>10.2f} {s['mean_confidence']:>8.1f}"
        )
    sh = stress["macro_rate_shock_plus_200bps"]
    print(
        f"{sh['slice']:<24} {sh['count']:>6d} "
        f"PriceMAE={sh['shocked_price_mae']:.3f} | "
        f"Cov90={sh['shocked_price_coverage_90']*100:.1f}% | "
        f"AvgPriceChg={sh['mean_price_change']:.3f} | "
        f"SpreadDrift={sh['spread_drift_bps']:.4f}bps"
    )

    print("\n--- Systems Performance ---")
    print(
        f"Latency (p50/p95/p99): {sys_p['latency_p50_ms']:.3f} / "
        f"{sys_p['latency_p95_ms']:.3f} / {sys_p['latency_p99_ms']:.3f} ms | "
        f"Batch: {sys_p['batch_throughput_bonds_per_sec']:.1f} bonds/s | "
        f"8-Thread: {sys_p['concurrent_8t_throughput_bonds_per_sec']:.1f} bonds/s | "
        f"Peak RAM: {sys_p['peak_ram_mb']:.1f} MB | "
        f"Runtime: {sys_p['total_runtime_sec']:.2f} s"
    )
    print("=" * 78 + "\n")
