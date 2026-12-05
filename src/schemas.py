"""Strict Pydantic v2 data schemas for illiquid fixed-income valuation."""

from __future__ import annotations

from datetime import date
from typing import Dict, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, model_validator

DayCountConvention = Literal["ACT/365F", "ACT/ACT", "30/360"]
Rating = Literal["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-"]
Seniority = Literal["Secured", "Senior Unsecured", "Subordinated"]

RATINGS_ORDER = ("AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-")
RATING_TO_INT: Dict[str, int] = {r: idx for idx, r in enumerate(RATINGS_ORDER)}
SENIORITY_TO_INT: Dict[str, int] = {
    "Secured": 0,
    "Senior Unsecured": 1,
    "Subordinated": 2,
}


class YieldCurvePoint(BaseModel):
    """Single point on a sovereign zero-coupon yield curve."""

    model_config = ConfigDict(frozen=True)

    tenor_years: float = Field(gt=0.0, le=50.0, description="Maturity in years")
    zero_rate: float = Field(
        ge=-0.05, le=0.50, description="Continuously/annually compounded zero rate (decimal)"
    )


class BondInstrument(BaseModel):
    """Static and contractual attributes of a corporate bond instrument."""

    model_config = ConfigDict(extra="ignore")

    bond_id: str = Field(min_length=1)
    issuer_id: str = Field(min_length=1)
    rating: Rating
    sector: str = Field(min_length=1)
    seniority: Seniority = "Senior Unsecured"
    issue_date: date
    maturity_date: date
    coupon_rate: float = Field(ge=0.0, le=0.50, description="Annual coupon rate (decimal)")
    coupon_frequency: int = Field(
        default=2, ge=0, le=12, description="Coupons per year (0 for zero-coupon)"
    )
    day_count: DayCountConvention = "ACT/365F"
    face_value: float = Field(default=100.0, gt=0.0)
    issue_size_cr: float = Field(default=500.0, gt=0.0)
    is_callable: bool = False
    listed: bool = True
    days_stale: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Optional explicit days since last observed trade",
    )

    @model_validator(mode="after")
    def _validate_dates_and_coupon(self) -> "BondInstrument":
        if self.maturity_date <= self.issue_date:
            raise ValueError("maturity_date must be strictly after issue_date")
        if self.coupon_rate == 0.0:
            if self.coupon_frequency not in (0, 1, 2, 4, 12):
                raise ValueError("coupon_frequency must be one of {0, 1, 2, 4, 12}")
        else:
            if self.coupon_frequency not in (1, 2, 4, 12):
                raise ValueError(
                    "coupon_frequency must be one of {1, 2, 4, 12} when coupon_rate > 0"
                )
        return self


class MarketTrade(BaseModel):
    """Historical secondary-market corporate bond trade observation."""

    model_config = ConfigDict(frozen=True)

    trade_id: str = Field(min_length=1)
    bond_id: str = Field(min_length=1)
    issuer_id: str = Field(min_length=1)
    trade_date: date
    rating: Rating
    sector: str = Field(min_length=1)
    seniority: Seniority
    tenor_at_trade: float = Field(gt=0.0, le=50.0)
    coupon_rate: float = Field(ge=0.0, le=0.50)
    ytm: float = Field(gt=-0.05, lt=1.0)
    sovereign_zero_rate: float = Field(gt=-0.05, lt=0.50)
    credit_spread_bps: float
    trade_size_cr: float = Field(default=25.0, gt=0.0)


class IntervalBounds(BaseModel):
    """Calibrated lower and upper prediction interval bounds."""

    model_config = ConfigDict(frozen=True)

    low: float
    high: float

    @model_validator(mode="after")
    def _check_order(self) -> "IntervalBounds":
        if self.low > self.high + 1e-9:
            raise ValueError(f"Interval crossing detected: low={self.low} > high={self.high}")
        return self


class UncertaintyBreakdown(BaseModel):
    """Decomposition of predictive uncertainty into market vs. liquidity components."""

    model_config = ConfigDict(frozen=True)

    aleatoric_bps: float = Field(ge=0.0)
    epistemic_bps: float = Field(ge=0.0)
    total_half_width_90_bps: float = Field(ge=0.0)
    liquidity_scale_factor: float = Field(ge=1.0)
    days_stale: float = Field(ge=0.0)
    n_eff: float = Field(ge=0.0)
    comp_dispersion_bps: float = Field(ge=0.0)


class ValuationOutput(BaseModel):
    """Complete deterministic and calibrated valuation output for a single bond."""

    model_config = ConfigDict(frozen=True)

    bond_id: str
    valuation_date: date
    clean_price: float
    dirty_price: float
    accrued_interest: float = Field(ge=0.0)
    ytm: float
    sovereign_zero_rate: float
    credit_spread_bps: float = Field(ge=0.0)
    modified_duration: float = Field(ge=0.0)
    convexity: float = Field(ge=0.0)
    dv01: float = Field(ge=0.0)
    spread_intervals_bps: Dict[str, IntervalBounds]
    price_intervals: Dict[str, IntervalBounds]
    confidence_score: float = Field(ge=0.0, le=100.0)
    uncertainty: UncertaintyBreakdown
