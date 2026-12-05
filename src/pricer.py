"""Exact deterministic fixed-income pricer and analytics calculator."""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date
from typing import List, Tuple

from src.curve import NelsonSiegelSvenssonCurve
from src.schemas import BondInstrument, DayCountConvention


@dataclass(frozen=True)
class PricerResult:
    """Deterministic cash-flow pricing and first/second-order risk sensitivities."""

    clean_price: float
    dirty_price: float
    accrued_interest: float
    ytm: float
    modified_duration: float
    convexity: float
    dv01: float
    years_to_maturity: float


def year_fraction(
    start_date: date,
    end_date: date,
    day_count: DayCountConvention = "ACT/365F",
) -> float:
    """Compute exact year fraction between two dates under the specified convention."""
    if end_date <= start_date:
        return 0.0

    if day_count == "ACT/365F":
        return (end_date - start_date).days / 365.0

    if day_count == "30/360":
        d1 = min(start_date.day, 30)
        d2 = 30 if (end_date.day == 31 and d1 == 30) else end_date.day
        days_360 = (
            (end_date.year - start_date.year) * 360
            + (end_date.month - start_date.month) * 30
            + (d2 - d1)
        )
        return days_360 / 360.0

    if day_count == "ACT/ACT":
        total = 0.0
        for year in range(start_date.year, end_date.year + 1):
            seg_start = max(start_date, date(year, 1, 1))
            seg_end = min(end_date, date(year + 1, 1, 1))
            if seg_end > seg_start:
                denom = 366.0 if calendar.isleap(year) else 365.0
                total += (seg_end - seg_start).days / denom
        return total

    raise ValueError(f"Unsupported day count convention: {day_count}")


def _shift_months_back(anchor_date: date, months_back: int, anchor_day: int) -> date:
    """Shift a date backwards by an integer number of months, preserving end-of-month day."""
    total_months = (anchor_date.year * 12 + (anchor_date.month - 1)) - months_back
    year, month_zero = divmod(total_months, 12)
    month = month_zero + 1
    max_day = calendar.monthrange(year, month)[1]
    day = min(anchor_day, max_day)
    return date(year, month, day)


def generate_coupon_schedule(
    issue_date: date,
    maturity_date: date,
    coupon_frequency: int,
) -> List[date]:
    """Generate sorted coupon payment dates backwards from maturity_date (> issue_date)."""
    if coupon_frequency <= 0:
        return []
    step_months = 12 // coupon_frequency
    anchor_day = maturity_date.day
    dates: List[date] = []
    idx = 0
    while True:
        dt = _shift_months_back(maturity_date, idx * step_months, anchor_day)
        if dt <= issue_date:
            break
        dates.append(dt)
        idx += 1
    dates.reverse()
    return dates


def compute_accrued_interest(
    bond: BondInstrument,
    valuation_date: date,
) -> Tuple[float, date, date]:
    """Compute exact accrued interest and bounding coupon dates (prev_coupon, next_coupon)."""
    if bond.coupon_rate == 0.0 or bond.coupon_frequency == 0:
        return 0.0, bond.issue_date, bond.maturity_date

    schedule = generate_coupon_schedule(
        bond.issue_date, bond.maturity_date, bond.coupon_frequency
    )
    if not schedule:
        return 0.0, bond.issue_date, bond.maturity_date

    prev_coupon = bond.issue_date
    next_coupon = bond.maturity_date
    for dt in schedule:
        if dt <= valuation_date:
            prev_coupon = dt
        else:
            next_coupon = dt
            break

    if valuation_date <= bond.issue_date or valuation_date >= bond.maturity_date:
        return 0.0, prev_coupon, next_coupon
    if valuation_date == prev_coupon:
        return 0.0, prev_coupon, next_coupon

    if bond.day_count == "ACT/ACT":
        period_days = max((next_coupon - prev_coupon).days, 1)
        accrued_days = (valuation_date - prev_coupon).days
        coupon_cash = bond.face_value * bond.coupon_rate / bond.coupon_frequency
        ai = coupon_cash * (accrued_days / period_days)
    else:
        ai = (
            bond.face_value
            * bond.coupon_rate
            * year_fraction(prev_coupon, valuation_date, bond.day_count)
        )
    return float(max(ai, 0.0)), prev_coupon, next_coupon


def price_from_ytm(
    bond: BondInstrument,
    valuation_date: date,
    ytm: float,
) -> PricerResult:
    """Deterministically price a bond and compute duration, convexity, and DV01 from YTM."""
    face = bond.face_value
    if valuation_date >= bond.maturity_date:
        return PricerResult(
            clean_price=face,
            dirty_price=face,
            accrued_interest=0.0,
            ytm=float(ytm),
            modified_duration=0.0,
            convexity=0.0,
            dv01=0.0,
            years_to_maturity=0.0,
        )

    years_to_mat = year_fraction(valuation_date, bond.maturity_date, bond.day_count)

    # Zero-coupon bond exact pricing (semi-annual bond-equivalent yield convention)
    if bond.coupon_rate == 0.0 or bond.coupon_frequency == 0:
        f_disc = 2.0
        base = max(1.0 + ytm / f_disc, 1e-6)
        tau = f_disc * years_to_mat
        dirty = face * (base ** (-tau))
        mod_dur = years_to_mat / base
        convexity = years_to_mat * (years_to_mat + 0.5) / (base * base)
        dv01 = mod_dur * dirty * 1e-4
        return PricerResult(
            clean_price=float(dirty),
            dirty_price=float(dirty),
            accrued_interest=0.0,
            ytm=float(ytm),
            modified_duration=float(mod_dur),
            convexity=float(convexity),
            dv01=float(dv01),
            years_to_maturity=float(years_to_mat),
        )

    freq = float(bond.coupon_frequency)
    coupon_cash = face * bond.coupon_rate / freq
    schedule = generate_coupon_schedule(
        bond.issue_date, bond.maturity_date, bond.coupon_frequency
    )
    future_dates = [d for d in schedule if d > valuation_date]
    if not future_dates:
        future_dates = [bond.maturity_date]

    ai, prev_coupon, next_coupon = compute_accrued_interest(bond, valuation_date)

    if valuation_date == prev_coupon:
        w = 1.0
    elif bond.day_count == "ACT/ACT":
        period_days = max((next_coupon - prev_coupon).days, 1)
        w = max((next_coupon - valuation_date).days, 0) / period_days
    else:
        period_frac = year_fraction(prev_coupon, next_coupon, bond.day_count)
        rem_frac = year_fraction(valuation_date, next_coupon, bond.day_count)
        w = rem_frac / period_frac if period_frac > 0 else 1.0

    base = max(1.0 + ytm / freq, 1e-6)
    dirty = 0.0
    dp_dy = 0.0
    d2p_dy2 = 0.0

    n_flows = len(future_dates)
    for k in range(n_flows):
        tau_k = w + k
        cf = coupon_cash + (face if k == n_flows - 1 else 0.0)
        df = base ** (-tau_k)
        pv = cf * df
        dirty += pv
        dp_dy -= (tau_k / freq) * cf * (base ** (-tau_k - 1.0))
        d2p_dy2 += (tau_k * (tau_k + 1.0) / (freq * freq)) * cf * (base ** (-tau_k - 2.0))

    clean = dirty - ai
    mod_dur = -dp_dy / dirty if dirty > 0 else 0.0
    convexity = d2p_dy2 / dirty if dirty > 0 else 0.0
    dv01 = -dp_dy * 1e-4

    return PricerResult(
        clean_price=float(clean),
        dirty_price=float(dirty),
        accrued_interest=float(ai),
        ytm=float(ytm),
        modified_duration=float(mod_dur),
        convexity=float(convexity),
        dv01=float(dv01),
        years_to_maturity=float(years_to_mat),
    )


def price_from_spread(
    bond: BondInstrument,
    valuation_date: date,
    curve: NelsonSiegelSvenssonCurve,
    spread_bps: float,
) -> Tuple[PricerResult, float]:
    """Map credit spread (bps over sovereign zero curve) deterministically to bond price."""
    tenor = max(year_fraction(valuation_date, bond.maturity_date, bond.day_count), 1e-4)
    sov_zero = float(curve.zero_rate(tenor))
    ytm = sov_zero + float(spread_bps) / 10000.0
    return price_from_ytm(bond, valuation_date, ytm), sov_zero
