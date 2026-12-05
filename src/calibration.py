"""Scaled Conformalized Quantile Regression (CQR) & deterministic price mapping."""

from __future__ import annotations

from datetime import date
from typing import Dict, List, Sequence, Tuple
import numpy as np

from src.comparables import ComparableMatrixPricer
from src.curve import NelsonSiegelSvenssonCurve
from src.model import HybridSpreadModel, build_feature_row
from src.pricer import price_from_spread, year_fraction
from src.schemas import (
    BondInstrument,
    IntervalBounds,
    UncertaintyBreakdown,
    ValuationOutput,
)

NOMINAL_LEVELS: Tuple[Tuple[str, float], ...] = (
    ("50", 0.50),
    ("80", 0.80),
    ("90", 0.90),
    ("95", 0.95),
)


def _finite_sample_quantile(scores: np.ndarray, level: float) -> float:
    """Compute exact finite-sample conformal quantile ceil((n+1)*level)/n."""
    n = len(scores)
    if n == 0:
        return 1.0
    k = int(np.ceil((n + 1) * level))
    k = min(max(k, 1), n)
    sorted_scores = np.sort(scores)
    return float(sorted_scores[k - 1])


class ScaledCQRCalibrator:
    """Scaled Conformalized Quantile Regression calibrator for illiquid bond spreads."""

    def __init__(self, gamma: float = 0.15, eta: float = 0.45) -> None:
        if gamma <= 0.0 or eta <= 0.0:
            raise ValueError("gamma and eta must be strictly positive")
        self.gamma = float(gamma)
        self.eta = float(eta)
        self.multipliers: Dict[str, float] = {}
        self._fitted = False

    def liquidity_scale(
        self,
        days_stale: np.ndarray,
        n_eff: np.ndarray,
    ) -> np.ndarray:
        """Compute sigma_liq(x) = 1 + gamma * log1p(days_stale) + eta / sqrt(1 + n_eff)."""
        ds = np.maximum(np.asarray(days_stale, dtype=np.float64), 0.0)
        ne = np.maximum(np.asarray(n_eff, dtype=np.float64), 0.0)
        return 1.0 + self.gamma * np.log1p(ds) + self.eta / np.sqrt(1.0 + ne)

    @staticmethod
    def _base_asymmetric_scales(raw_q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract median q50 and positive lower/upper asymmetric spread scales."""
        q05 = raw_q[:, 0]
        q25 = raw_q[:, 1]
        q50 = np.maximum(raw_q[:, 2], 0.0)
        q75 = raw_q[:, 3]
        q95 = raw_q[:, 4]

        # Blend outer 90% and inner 50% quantile spreads so all quantile trees contribute
        h_lo = 0.70 * (q50 - q05) + 0.30 * 2.0 * (q50 - q25)
        h_hi = 0.70 * (q95 - q50) + 0.30 * 2.0 * (q75 - q50)
        h_lo = np.maximum(h_lo, 4.0)
        h_hi = np.maximum(h_hi, 4.0)
        return q50, h_lo, h_hi

    def fit(
        self,
        raw_quantiles_cal: np.ndarray,
        y_cal_bps: np.ndarray,
        days_stale_cal: np.ndarray,
        n_eff_cal: np.ndarray,
    ) -> "ScaledCQRCalibrator":
        """Fit finite-sample scaled conformity multipliers across 50/80/90/95% tiers."""
        y_arr = np.asarray(y_cal_bps, dtype=np.float64)
        q50, h_lo, h_hi = self._base_asymmetric_scales(raw_quantiles_cal)
        sigma = self.liquidity_scale(days_stale_cal, n_eff_cal)

        # Normalized signed residual wrt asymmetric local scale * liquidity scale
        err_lo = (q50 - y_arr) / (h_lo * sigma)
        err_hi = (y_arr - q50) / (h_hi * sigma)
        scores = np.maximum(err_lo, err_hi)

        self.multipliers.clear()
        prev_m = 0.05
        for key, level in NOMINAL_LEVELS:
            m = _finite_sample_quantile(scores, level)
            m = max(m, prev_m)
            self.multipliers[key] = float(m)
            prev_m = float(m)

        self._fitted = True
        return self

    def predict_spread_intervals(
        self,
        raw_quantiles: np.ndarray,
        days_stale: np.ndarray,
        n_eff: np.ndarray,
    ) -> Dict[str, object]:
        """Compute calibrated non-crossing spread bounds and aleatoric/epistemic split."""
        if not self._fitted:
            raise RuntimeError("ScaledCQRCalibrator must be fitted before inference")

        q_arr = np.atleast_2d(np.asarray(raw_quantiles, dtype=np.float64))
        ds_arr = np.atleast_1d(np.asarray(days_stale, dtype=np.float64))
        ne_arr = np.atleast_1d(np.asarray(n_eff, dtype=np.float64))

        q50, h_lo, h_hi = self._base_asymmetric_scales(q_arr)
        sigma = self.liquidity_scale(ds_arr, ne_arr)

        intervals: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for key, _ in NOMINAL_LEVELS:
            m = self.multipliers[key]
            low = np.maximum(q50 - m * h_lo * sigma, 0.0)
            high = np.maximum(q50 + m * h_hi * sigma, q50)
            intervals[key] = (low, high)

        m90 = self.multipliers["90"]
        aleatoric = 0.5 * m90 * (h_lo + h_hi)
        epistemic = aleatoric * np.maximum(sigma - 1.0, 0.0)
        lo90, hi90 = intervals["90"]
        half_width_90 = 0.5 * (hi90 - lo90)

        return {
            "point_spread_bps": q50,
            "intervals": intervals,
            "sigma_liq": sigma,
            "aleatoric_bps": aleatoric,
            "epistemic_bps": epistemic,
            "half_width_90_bps": half_width_90,
        }


def compute_confidence_score(width_90_bps: float) -> float:
    """Map 90% calibrated spread width (bps) smoothly onto a [1.0, 99.5] score."""
    w = max(float(width_90_bps), 0.0)
    score = 100.0 / (1.0 + (w / 90.0) ** 1.35)
    return float(np.clip(score, 1.0, 99.5))


class IlliquidValuationEngine:
    """End-to-end thread-safe valuation pipeline combining comps, LightGBM, CQR & pricer."""

    def __init__(
        self,
        comparables: ComparableMatrixPricer,
        model: HybridSpreadModel,
        calibrator: ScaledCQRCalibrator,
    ) -> None:
        self.comparables = comparables
        self.model = model
        self.calibrator = calibrator

    def value_bond(
        self,
        bond: BondInstrument,
        valuation_date: date,
        curve: NelsonSiegelSvenssonCurve,
        exclude_same_bond: bool = True,
    ) -> ValuationOutput:
        """Value a single bond deterministically with calibrated uncertainty intervals."""
        tenor = max(year_fraction(valuation_date, bond.maturity_date, bond.day_count), 1e-4)
        comp = self.comparables.estimate_bond(
            bond=bond,
            valuation_date=valuation_date,
            tenor_years=tenor,
            exclude_same_bond=exclude_same_bond,
        )
        x_row = build_feature_row(
            bond=bond,
            valuation_date=valuation_date,
            comp_spread_bps=comp.comp_spread_bps,
            comp_dispersion_bps=comp.comp_dispersion_bps,
            n_eff=comp.n_eff,
            days_stale=comp.days_stale,
            tenor_years=tenor,
        )
        raw_q = self.model.predict_quantiles(x_row[np.newaxis, :])
        cal = self.calibrator.predict_spread_intervals(
            raw_quantiles=raw_q,
            days_stale=np.array([comp.days_stale], dtype=np.float64),
            n_eff=np.array([comp.n_eff], dtype=np.float64),
        )

        spread_mid = float(cal["point_spread_bps"][0])
        mid_res, sov_rate = price_from_spread(bond, valuation_date, curve, spread_mid)

        spread_intervals: Dict[str, IntervalBounds] = {}
        price_intervals: Dict[str, IntervalBounds] = {}
        raw_intervals = cal["intervals"]

        for key, _ in NOMINAL_LEVELS:
            s_lo = float(raw_intervals[key][0][0])
            s_hi = float(raw_intervals[key][1][0])
            # Guarantee non-crossing around point spread
            s_lo = min(s_lo, spread_mid)
            s_hi = max(s_hi, spread_mid)
            spread_intervals[key] = IntervalBounds(low=s_lo, high=s_hi)

            # Higher spread => lower bond price (monotone reverse mapping)
            p_at_hi_spread, _ = price_from_spread(bond, valuation_date, curve, s_hi)
            p_at_lo_spread, _ = price_from_spread(bond, valuation_date, curve, s_lo)
            p_low = min(p_at_hi_spread.clean_price, mid_res.clean_price)
            p_high = max(p_at_lo_spread.clean_price, mid_res.clean_price)
            price_intervals[key] = IntervalBounds(low=p_low, high=p_high)

        width_90 = spread_intervals["90"].high - spread_intervals["90"].low
        confidence = compute_confidence_score(width_90)

        uncertainty = UncertaintyBreakdown(
            aleatoric_bps=float(cal["aleatoric_bps"][0]),
            epistemic_bps=float(cal["epistemic_bps"][0]),
            total_half_width_90_bps=float(cal["half_width_90_bps"][0]),
            liquidity_scale_factor=float(cal["sigma_liq"][0]),
            days_stale=float(comp.days_stale),
            n_eff=float(comp.n_eff),
            comp_dispersion_bps=float(comp.comp_dispersion_bps),
        )

        return ValuationOutput(
            bond_id=bond.bond_id,
            valuation_date=valuation_date,
            clean_price=mid_res.clean_price,
            dirty_price=mid_res.dirty_price,
            accrued_interest=mid_res.accrued_interest,
            ytm=mid_res.ytm,
            sovereign_zero_rate=sov_rate,
            credit_spread_bps=spread_mid,
            modified_duration=mid_res.modified_duration,
            convexity=mid_res.convexity,
            dv01=mid_res.dv01,
            spread_intervals_bps=spread_intervals,
            price_intervals=price_intervals,
            confidence_score=confidence,
            uncertainty=uncertainty,
        )

    def value_batch(
        self,
        bonds: Sequence[BondInstrument],
        valuation_date: date,
        curve: NelsonSiegelSvenssonCurve,
        exclude_same_bond: bool = True,
    ) -> List[ValuationOutput]:
        """Value a sequence of bonds deterministically."""
        return [
            self.value_bond(
                bond=b,
                valuation_date=valuation_date,
                curve=curve,
                exclude_same_bond=exclude_same_bond,
            )
            for b in bonds
        ]
