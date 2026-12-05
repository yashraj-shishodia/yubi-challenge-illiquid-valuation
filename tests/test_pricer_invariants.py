"""Financial mathematics and deterministic fixed-income pricer invariant tests."""

from __future__ import annotations

from datetime import date, timedelta
import math
import pytest

from src.pricer import compute_accrued_interest, price_from_ytm, year_fraction
from src.schemas import BondInstrument, DayCountConvention


def _make_bond(
    coupon_rate: float = 0.08,
    coupon_frequency: int = 2,
    day_count: DayCountConvention = "ACT/365F",
    issue_date: date = date(2022, 6, 15),
    maturity_date: date = date(2030, 6, 15),
    face_value: float = 100.0,
) -> BondInstrument:
    return BondInstrument(
        bond_id="TEST_BOND",
        issuer_id="TEST_ISS",
        rating="AA",
        sector="PSU",
        seniority="Senior Unsecured",
        issue_date=issue_date,
        maturity_date=maturity_date,
        coupon_rate=coupon_rate,
        coupon_frequency=coupon_frequency,
        day_count=day_count,
        face_value=face_value,
    )


@pytest.mark.parametrize("freq", [1, 2, 4, 12])
@pytest.mark.parametrize("day_count", ["ACT/365F", "ACT/ACT", "30/360"])
def test_par_pricing_on_coupon_date(freq: int, day_count: DayCountConvention) -> None:
    """When coupon == yield on a coupon date, clean price must equal face value."""
    bond = _make_bond(coupon_rate=0.075, coupon_frequency=freq, day_count=day_count)
    val_date = date(2025, 6, 15)  # Exact coupon date
    res = price_from_ytm(bond, val_date, ytm=0.075)
    assert res.accrued_interest == pytest.approx(0.0, abs=1e-12)
    assert res.clean_price == pytest.approx(bond.face_value, abs=1e-6)
    assert res.dirty_price == pytest.approx(bond.face_value, abs=1e-6)


@pytest.mark.parametrize("day_count", ["ACT/365F", "ACT/ACT", "30/360"])
def test_dirty_equals_clean_plus_accrued(day_count: DayCountConvention) -> None:
    """Accounting identity: Dirty Price == Clean Price + Accrued Interest."""
    bond = _make_bond(coupon_rate=0.084, coupon_frequency=2, day_count=day_count)
    for offset in (0, 27, 91, 145, 182):
        val_date = date(2025, 6, 15) + timedelta(days=offset)
        res = price_from_ytm(bond, val_date, ytm=0.091)
        assert res.dirty_price == pytest.approx(
            res.clean_price + res.accrued_interest, abs=1e-9
        )
        assert res.accrued_interest >= 0.0


def test_price_yield_monotonicity_and_dv01_accuracy() -> None:
    """Higher yield must strictly lower price, and +1bp change must match DV01."""
    bond = _make_bond(coupon_rate=0.08, coupon_frequency=2, day_count="ACT/365F")
    val_date = date(2025, 9, 10)
    base_ytm = 0.085
    p_mid = price_from_ytm(bond, val_date, base_ytm)
    p_up = price_from_ytm(bond, val_date, base_ytm + 0.0001)
    p_dn = price_from_ytm(bond, val_date, base_ytm - 0.0001)

    assert p_up.clean_price < p_mid.clean_price < p_dn.clean_price
    assert p_up.dirty_price < p_mid.dirty_price < p_dn.dirty_price

    central_diff_dv01 = (p_dn.dirty_price - p_up.dirty_price) / 2.0
    assert central_diff_dv01 == pytest.approx(p_mid.dv01, abs=1e-4)
    assert p_mid.modified_duration > 0.0
    assert p_mid.convexity > 0.0


def test_pull_to_par_and_zero_coupon_exact() -> None:
    """Bond clean price converges to par as T->0, and zero-coupon formula is exact."""
    zcb = _make_bond(
        coupon_rate=0.0,
        coupon_frequency=0,
        day_count="ACT/365F",
        issue_date=date(2022, 1, 1),
        maturity_date=date(2030, 1, 1),
    )
    val_date = date(2025, 1, 1)
    ytm = 0.082
    res = price_from_ytm(zcb, val_date, ytm)
    t_exact = year_fraction(val_date, zcb.maturity_date, "ACT/365F")
    expected = zcb.face_value / ((1.0 + ytm / 2.0) ** (2.0 * t_exact))

    assert res.accrued_interest == 0.0
    assert res.clean_price == pytest.approx(expected, abs=1e-10)
    assert res.dirty_price == pytest.approx(expected, abs=1e-10)

    # Pull-to-par check for coupon bond near maturity
    cb = _make_bond(coupon_rate=0.095, coupon_frequency=2, maturity_date=date(2026, 6, 15))
    near_mat = date(2026, 6, 14)
    res_near = price_from_ytm(cb, near_mat, ytm=0.065)
    assert abs(res_near.clean_price - cb.face_value) < 0.05

    at_mat = price_from_ytm(cb, cb.maturity_date, ytm=0.065)
    assert at_mat.clean_price == pytest.approx(cb.face_value, abs=1e-12)


def test_day_count_conventions() -> None:
    """Verify ACT/365F, ACT/ACT (leap vs non-leap), and 30/360 fractions."""
    # ACT/365F: exact actual days / 365
    d1, d2 = date(2024, 1, 1), date(2025, 1, 1)  # 2024 is a leap year (366 days)
    assert year_fraction(d1, d2, "ACT/365F") == pytest.approx(366.0 / 365.0, abs=1e-12)

    # ACT/ACT: full leap year 2024 -> exactly 1.0
    assert year_fraction(d1, d2, "ACT/ACT") == pytest.approx(1.0, abs=1e-12)

    # 30/360: 2024-01-31 to 2024-03-31 -> d1=30, d2=30 => 60/360
    assert year_fraction(date(2024, 1, 31), date(2024, 3, 31), "30/360") == pytest.approx(
        60.0 / 360.0, abs=1e-12
    )

    # Accrued interest on ACT/365F vs 30/360 sanity
    bond = _make_bond(coupon_rate=0.10, coupon_frequency=2, day_count="30/360")
    ai, _, _ = compute_accrued_interest(bond, date(2025, 9, 15))
    assert math.isfinite(ai) and ai == pytest.approx(2.5, abs=1e-9)
