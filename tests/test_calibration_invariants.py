"""Calibration, non-crossing, staleness monotonicity, and NSS curve tests."""

from __future__ import annotations

from datetime import date
import numpy as np
import pytest

from src.calibration import NOMINAL_LEVELS, ScaledCQRCalibrator
from src.curve import default_indian_gsec_curve
from src.evaluator import _calibration_metrics, _raw_quantile_intervals, train_and_calibrate_engine
from src.model import build_feature_matrix
from src.schemas import BondInstrument


@pytest.fixture(scope="module")
def trained_bundle():
    return train_and_calibrate_engine(seed=42)


@pytest.mark.parametrize("shape", ["normal", "flat", "inverted"])
def test_nss_curve_stability_across_regimes(shape: str) -> None:
    """NSS fitter must converge accurately on normal, flat, and inverted yield curves."""
    curve = default_indian_gsec_curve(shape=shape)
    grid = np.array([0.25, 1.0, 3.0, 5.0, 10.0, 20.0])
    rates = curve.zero_rate(grid)
    dfs = curve.discount_factor(grid)

    assert np.all(np.isfinite(rates))
    assert np.all(np.diff(dfs) < 0.0)  # Strictly decreasing discount factors
    if shape == "normal":
        assert rates[-1] > rates[0]
    elif shape == "flat":
        assert np.max(np.abs(rates - 0.0700)) < 5e-4
    elif shape == "inverted":
        assert rates[0] > rates[-1]


def test_non_crossing_non_negative_and_price_reversal(trained_bundle) -> None:
    """Spread quantiles must be non-negative & nested; prices must reverse strictly."""
    ds = trained_bundle.dataset
    engine = trained_bundle.engine

    for obs in ds.test_obs[:80]:
        out = engine.value_bond(obs.bond, obs.valuation_date, ds.curve, exclude_same_bond=True)
        assert out.credit_spread_bps >= 0.0

        s50 = out.spread_intervals_bps["50"]
        s80 = out.spread_intervals_bps["80"]
        s90 = out.spread_intervals_bps["90"]
        s95 = out.spread_intervals_bps["95"]

        assert 0.0 <= s95.low <= s90.low <= s80.low <= s50.low <= out.credit_spread_bps
        assert out.credit_spread_bps <= s50.high <= s80.high <= s90.high <= s95.high

        p50 = out.price_intervals["50"]
        p80 = out.price_intervals["80"]
        p90 = out.price_intervals["90"]
        p95 = out.price_intervals["95"]

        assert p95.low <= p90.low <= p80.low <= p50.low <= out.clean_price
        assert out.clean_price <= p50.high <= p80.high <= p90.high <= p95.high


def test_epistemic_staleness_and_n_eff_monotonicity(trained_bundle) -> None:
    """Increasing days_stale or decreasing n_eff must strictly widen spread intervals."""
    calibrator: ScaledCQRCalibrator = trained_bundle.calibrator
    raw_q = np.array([[105.0, 120.0, 135.0, 152.0, 175.0]], dtype=np.float64)

    # 1. Increasing days_stale at fixed n_eff
    widths_stale = []
    epistemic_stale = []
    for ds_val in (1.0, 15.0, 60.0, 150.0):
        pred = calibrator.predict_spread_intervals(
            raw_quantiles=raw_q,
            days_stale=np.array([ds_val]),
            n_eff=np.array([12.0]),
        )
        lo90, hi90 = pred["intervals"]["90"]
        widths_stale.append(float(hi90[0] - lo90[0]))
        epistemic_stale.append(float(pred["epistemic_bps"][0]))

    assert all(b > a for a, b in zip(widths_stale, widths_stale[1:]))
    assert all(b > a for a, b in zip(epistemic_stale, epistemic_stale[1:]))

    # 2. Decreasing n_eff at fixed days_stale
    widths_neff = []
    for ne_val in (40.0, 10.0, 2.0, 0.0):
        pred = calibrator.predict_spread_intervals(
            raw_quantiles=raw_q,
            days_stale=np.array([25.0]),
            n_eff=np.array([ne_val]),
        )
        lo90, hi90 = pred["intervals"]["90"]
        widths_neff.append(float(hi90[0] - lo90[0]))

    assert all(b > a for a, b in zip(widths_neff, widths_neff[1:]))

    # 3. End-to-end BondInstrument explicit days_stale monotonicity
    engine = trained_bundle.engine
    curve = trained_bundle.dataset.curve
    val_date = trained_bundle.dataset.valuation_date
    w_end_to_end = []
    conf_end_to_end = []
    for ds_val in (3.0, 45.0, 160.0):
        b = BondInstrument(
            bond_id="MONO_CHECK",
            issuer_id="ISS_001",
            rating="AA",
            sector="NBFC",
            seniority="Senior Unsecured",
            issue_date=date(2022, 1, 1),
            maturity_date=date(2030, 1, 1),
            coupon_rate=0.082,
            coupon_frequency=2,
            day_count="ACT/365F",
            days_stale=ds_val,
        )
        out = engine.value_bond(b, val_date, curve)
        w_end_to_end.append(out.spread_intervals_bps["90"].high - out.spread_intervals_bps["90"].low)
        conf_end_to_end.append(out.confidence_score)

    assert all(b > a for a, b in zip(w_end_to_end, w_end_to_end[1:]))
    assert all(b < a for a, b in zip(conf_end_to_end, conf_end_to_end[1:]))


def test_cqr_coverage_and_mce_improvement(trained_bundle) -> None:
    """Scaled CQR must stay tightly calibrated and beat raw uncalibrated quantiles on MCE."""
    ds = trained_bundle.dataset
    x_test, _, _, ne_test, ds_test = build_feature_matrix(
        bonds=[o.bond for o in ds.test_obs],
        valuation_dates=[o.valuation_date for o in ds.test_obs],
        pricer_comps=trained_bundle.comparables,
        exclude_same_bond=True,
    )
    y_test = np.array([o.true_spread_bps for o in ds.test_obs], dtype=np.float64)
    raw_q = trained_bundle.model.predict_quantiles(x_test)

    raw_metrics = _calibration_metrics(y_test, _raw_quantile_intervals(raw_q), raw_q[:, 2])
    cqr_pred = trained_bundle.calibrator.predict_spread_intervals(raw_q, ds_test, ne_test)
    cqr_metrics = _calibration_metrics(y_test, cqr_pred["intervals"], cqr_pred["point_spread_bps"])

    assert cqr_metrics["mce"] < raw_metrics["mce"]
    assert cqr_metrics["mce"] < 0.03
    for key, nominal in NOMINAL_LEVELS:
        assert abs(cqr_metrics["coverage"][key] - nominal) <= 0.04
