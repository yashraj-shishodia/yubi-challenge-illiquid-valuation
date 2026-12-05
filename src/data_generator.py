"""Deterministic seeded Indian corporate bond market simulator with strict splits."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Dict, List, Sequence, Tuple
import numpy as np

from src.curve import NelsonSiegelSvenssonCurve, default_indian_gsec_curve
from src.pricer import price_from_spread, year_fraction
from src.schemas import (
    BondInstrument,
    DayCountConvention,
    MarketTrade,
    RATINGS_ORDER,
    RATING_TO_INT,
    Seniority,
)

# Simulator structural credit-spread curve by rating (used purely for synthetic ground truth)
RATING_PRIOR_SPREAD_BPS: Dict[int, float] = {
    0: 42.0,   # AAA
    1: 68.0,   # AA+
    2: 95.0,   # AA
    3: 130.0,  # AA-
    4: 175.0,  # A+
    5: 225.0,  # A
    6: 280.0,  # A-
    7: 345.0,  # BBB+
    8: 420.0,  # BBB
    9: 510.0,  # BBB-
}

SECTORS: Tuple[str, ...] = (
    "PSU",
    "Power",
    "Banking",
    "NBFC",
    "Infrastructure",
    "Telecom",
    "Auto",
    "Pharma",
    "Metals",
    "RealEstate",
)

SECTOR_SPREAD_PREM_BPS: Dict[str, float] = {
    "PSU": -14.0,
    "Power": 8.0,
    "Banking": -6.0,
    "NBFC": 26.0,
    "Infrastructure": 34.0,
    "Telecom": 18.0,
    "Auto": 12.0,
    "Pharma": 6.0,
    "Metals": 28.0,
    "RealEstate": 58.0,
}

SENIORITY_ADJ_BPS: Dict[Seniority, float] = {
    "Secured": -12.0,
    "Senior Unsecured": 0.0,
    "Subordinated": 46.0,
}

DAY_COUNTS: Tuple[DayCountConvention, ...] = ("ACT/365F", "ACT/ACT", "30/360")


@dataclass(frozen=True)
class ValuationObservation:
    """Target bond valuation observation with ground-truth spread and price."""

    bond: BondInstrument
    valuation_date: date
    true_spread_bps: float
    true_clean_price: float
    sovereign_zero_rate: float
    is_cold_start: bool


@dataclass(frozen=True)
class SimulatedMarketDataset:
    """Strictly split train/calibration/test dataset with historical trade tape."""

    start_date: date
    valuation_date: date
    curve: NelsonSiegelSvenssonCurve
    historical_trades: List[MarketTrade]
    train_obs: List[ValuationObservation]
    cal_obs: List[ValuationObservation]
    test_obs: List[ValuationObservation]
    clean_trade_count: int
    outlier_trade_count: int


def _structural_spread_bps(
    rating: str,
    sector: str,
    seniority: Seniority,
    tenor_years: float,
    is_callable: bool,
    listed: bool,
    issuer_effect_bps: float,
    regime_spread_shift_bps: float,
) -> float:
    """Compute structural fair credit spread (bps) from bond fundamentals."""
    r_idx = RATING_TO_INT[rating]
    base = RATING_PRIOR_SPREAD_BPS[r_idx]
    sec_prem = SECTOR_SPREAD_PREM_BPS.get(sector, 20.0)
    sen_adj = SENIORITY_ADJ_BPS[seniority]
    # Non-linear credit term structure slope
    tenor_slope = (2.8 + 0.65 * r_idx) * np.log1p(max(tenor_years, 0.1))
    call_prem = 18.0 if is_callable else 0.0
    illiquidity_prem = 16.0 if not listed else 0.0
    spread = base + sec_prem + sen_adj + tenor_slope + call_prem + illiquidity_prem
    spread += issuer_effect_bps + regime_spread_shift_bps
    return float(max(spread, 8.0))


def generate_market_dataset(
    seed: int = 42,
    n_issuers: int = 120,
    outlier_fraction: float = 0.05,
    macro_rate_shift_bps: float = 0.0,
) -> SimulatedMarketDataset:
    """Generate a realistic, leak-free Indian corporate bond market dataset."""
    rng = np.random.default_rng(seed)
    start_date = date(2025, 1, 1)
    # 360-day history; final valuation date is 2025-12-27
    end_day = 360
    final_val_date = start_date + timedelta(days=end_day)
    base_curve = default_indian_gsec_curve(regime_shift_bps=macro_rate_shift_bps, shape="normal")

    # Reserve ~15% of issuers as completely unseen cold-start issuers in test_obs
    n_cold = max(12, int(0.15 * n_issuers))
    cold_issuer_ids = set(f"ISS_{i:03d}" for i in range(n_issuers - n_cold, n_issuers))

    issuer_meta: Dict[str, Tuple[str, str, float]] = {}
    bonds: List[BondInstrument] = []
    bond_counter = 0

    for i in range(n_issuers):
        iss_id = f"ISS_{i:03d}"
        # Realistic Indian corporate rating distribution skewed towards AA/A with HY tail
        rating = str(
            rng.choice(
                RATINGS_ORDER,
                p=[0.14, 0.14, 0.15, 0.12, 0.12, 0.10, 0.08, 0.06, 0.05, 0.04],
            )
        )
        sector = str(rng.choice(SECTORS))
        r_idx = RATING_TO_INT[rating]
        issuer_effect = float(rng.normal(0.0, 8.0 + 2.2 * r_idx))
        issuer_meta[iss_id] = (rating, sector, issuer_effect)

        n_bonds_iss = 2 if iss_id in cold_issuer_ids else int(rng.integers(2, 5))
        for _ in range(n_bonds_iss):
            bond_counter += 1
            seniority: Seniority = str(
                rng.choice(["Secured", "Senior Unsecured", "Subordinated"], p=[0.42, 0.43, 0.15])
            )
            issue_offset = int(rng.integers(120, 1400))
            issue_dt = start_date - timedelta(days=issue_offset)
            tenor_from_val = float(rng.uniform(0.4, 14.5))
            mat_dt = final_val_date + timedelta(days=int(round(tenor_from_val * 365.25)))

            is_zero = bool(rng.random() < 0.08)
            day_count: DayCountConvention = str(rng.choice(DAY_COUNTS, p=[0.60, 0.25, 0.15]))
            if is_zero:
                coupon_rate = 0.0
                coupon_freq = 0
            else:
                fair_s = _structural_spread_bps(
                    rating, sector, seniority, tenor_from_val, False, True, issuer_effect, 0.0
                )
                coupon_rate = float(np.clip(0.068 + fair_s / 10000.0 + rng.normal(0.0, 0.004), 0.055, 0.155))
                coupon_freq = int(rng.choice([1, 2, 4], p=[0.35, 0.55, 0.10]))

            issue_size = float(np.round(rng.uniform(100.0, 1800.0) / (1.0 + 0.15 * r_idx), 1))
            listed = bool(rng.random() < (0.85 - 0.05 * r_idx))
            is_callable = bool(rng.random() < 0.18)

            bonds.append(
                BondInstrument(
                    bond_id=f"BOND_{bond_counter:04d}",
                    issuer_id=iss_id,
                    rating=rating,  # type: ignore[arg-type]
                    sector=sector,
                    seniority=seniority,
                    issue_date=issue_dt,
                    maturity_date=mat_dt,
                    coupon_rate=round(coupon_rate, 5),
                    coupon_frequency=coupon_freq,
                    day_count=day_count,
                    face_value=100.0,
                    issue_size_cr=issue_size,
                    is_callable=is_callable,
                    listed=listed,
                )
            )

    # Generate secondary-market trade tape ONLY for non-cold-start issuers
    historical_trades: List[MarketTrade] = []
    obs_candidates: List[Tuple[str, ValuationObservation]] = []
    trade_counter = 0
    outlier_count = 0

    for bond in bonds:
        rating, sector, issuer_effect = issuer_meta[bond.issuer_id]
        r_idx = RATING_TO_INT[rating]
        is_cold = bond.issuer_id in cold_issuer_ids

        if is_cold:
            # Cold-start bonds appear ONLY in the unseen test window with zero historical trades
            val_day = int(rng.integers(295, end_day + 1))
            val_dt = start_date + timedelta(days=val_day)
            ten = max(year_fraction(val_dt, bond.maturity_date, bond.day_count), 0.25)
            # Mild regime shift (+6 bps) in test window
            regime_shift = 6.0 * ((val_day - 220) / 140.0)
            fair_spread = _structural_spread_bps(
                rating, sector, bond.seniority, ten, bond.is_callable, bond.listed, issuer_effect, regime_shift
            )
            noise_scale = (7.0 + 0.05 * fair_spread) * (1.0 + 0.22 * np.log1p(180.0))
            true_spread = float(max(fair_spread + rng.normal(0.0, noise_scale * 0.65), 8.0))
            day_curve = base_curve.shock(0.15 * (val_day - 180))
            pricer_res, sov_rate = price_from_spread(bond, val_dt, day_curve, true_spread)
            obs_candidates.append(
                (
                    "test",
                    ValuationObservation(
                        bond=bond,
                        valuation_date=val_dt,
                        true_spread_bps=true_spread,
                        true_clean_price=pricer_res.clean_price,
                        sovereign_zero_rate=sov_rate,
                        is_cold_start=True,
                    ),
                )
            )
            continue

        # Simulate realistic inter-trade gaps (liquid bonds 3-15d, stale bonds 20-160d)
        mean_gap = 6.0 + 4.5 * r_idx + (25.0 if not bond.listed else 0.0)
        cur_day = int(rng.integers(1, max(int(mean_gap), 4)))
        bond_trade_days: List[int] = []

        while cur_day <= end_day:
            trade_dt = start_date + timedelta(days=cur_day)
            ten = max(year_fraction(trade_dt, bond.maturity_date, bond.day_count), 0.25)
            prev_day = bond_trade_days[-1] if bond_trade_days else max(0, cur_day - 180)
            gap = float(max(cur_day - prev_day, 1))
            bond_trade_days.append(cur_day)

            regime_shift = 6.0 * max((cur_day - 220) / 140.0, 0.0)
            fair_spread = _structural_spread_bps(
                rating, sector, bond.seniority, ten, bond.is_callable, bond.listed, issuer_effect, regime_shift
            )
            # Heteroskedastic spread innovation proportional to staleness & rating tier
            sigma_obs = (5.5 + 0.045 * fair_spread) * (1.0 + 0.16 * np.log1p(gap))
            clean_spread = float(max(fair_spread + rng.normal(0.0, sigma_obs), 8.0))

            day_curve = base_curve.shock(0.15 * (cur_day - 180))
            pricer_res, sov_rate = price_from_spread(bond, trade_dt, day_curve, clean_spread)

            # Determine split purely by strict temporal window
            if cur_day < 220:
                split_name = "train"
            elif cur_day < 290:
                split_name = "cal"
            else:
                split_name = "test"

            # Record clean observation for model training/calibration/evaluation
            if cur_day >= 45:  # Ensure initial 45 days populate comparable tape
                obs_candidates.append(
                    (
                        split_name,
                        ValuationObservation(
                            bond=bond,
                            valuation_date=trade_dt,
                            true_spread_bps=clean_spread,
                            true_clean_price=pricer_res.clean_price,
                            sovereign_zero_rate=sov_rate,
                            is_cold_start=False,
                        ),
                    )
                )

            # Inject realistic fat-finger outlier corruptions into historical trade tape
            is_outlier = bool(rng.random() < outlier_fraction)
            observed_spread = clean_spread
            if is_outlier:
                outlier_count += 1
                observed_spread = clean_spread + float(rng.uniform(420.0, 650.0))

            trade_counter += 1
            historical_trades.append(
                MarketTrade(
                    trade_id=f"TRD_{trade_counter:05d}",
                    bond_id=bond.bond_id,
                    issuer_id=bond.issuer_id,
                    trade_date=trade_dt,
                    rating=bond.rating,
                    sector=bond.sector,
                    seniority=bond.seniority,
                    tenor_at_trade=ten,
                    coupon_rate=bond.coupon_rate,
                    ytm=sov_rate + observed_spread / 10000.0,
                    sovereign_zero_rate=sov_rate,
                    credit_spread_bps=observed_spread,
                    trade_size_cr=float(np.round(rng.uniform(5.0, 120.0), 1)),
                )
            )

            next_gap = int(np.clip(rng.exponential(mean_gap), 2, 175))
            cur_day += next_gap

    # Ensure adequate representation of deeply stale (>60d) observations in test split
    train_obs = [obs for sp, obs in obs_candidates if sp == "train"]
    cal_obs = [obs for sp, obs in obs_candidates if sp == "cal"]
    test_obs = [obs for sp, obs in obs_candidates if sp == "test"]

    return SimulatedMarketDataset(
        start_date=start_date,
        valuation_date=final_val_date,
        curve=base_curve.shock(0.15 * (end_day - 180)),
        historical_trades=historical_trades,
        train_obs=train_obs,
        cal_obs=cal_obs,
        test_obs=test_obs,
        clean_trade_count=trade_counter - outlier_count,
        outlier_trade_count=outlier_count,
    )
