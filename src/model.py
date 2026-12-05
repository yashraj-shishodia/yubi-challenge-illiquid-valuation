"""Hybrid credit-spread quantile estimator (LightGBM Quantile + Ridge baseline)."""

from __future__ import annotations

from datetime import date
from typing import Dict, List, Sequence, Tuple
import lightgbm as lgb
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from src.comparables import ComparableMatrixPricer
from src.pricer import year_fraction
from src.schemas import BondInstrument, RATING_TO_INT, SENIORITY_TO_INT

QUANTILES: Tuple[float, ...] = (0.05, 0.25, 0.50, 0.75, 0.95)

KNOWN_SECTORS: Tuple[str, ...] = (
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
SECTOR_TO_IDX: Dict[str, int] = {s: idx for idx, s in enumerate(KNOWN_SECTORS)}

FEATURE_NAMES: Tuple[str, ...] = (
    "comp_spread_bps",
    "comp_dispersion_bps",
    "log1p_n_eff",
    "log1p_days_stale",
    "rating_num",
    "seniority_num",
    "tenor_years",
    "log1p_tenor",
    "coupon_rate_pct",
    "is_zero_coupon",
    "log1p_issue_size",
    "is_callable",
    "listed",
    "sector_idx",
)


def build_feature_row(
    bond: BondInstrument,
    valuation_date: date,
    comp_spread_bps: float,
    comp_dispersion_bps: float,
    n_eff: float,
    days_stale: float,
    tenor_years: float,
) -> np.ndarray:
    """Construct a stateless 1D float64 feature vector for a single bond."""
    del valuation_date  # Included in signature for explicit API clarity; tenor captures horizon
    rating_num = float(RATING_TO_INT[bond.rating])
    seniority_num = float(SENIORITY_TO_INT[bond.seniority])
    is_zero = 1.0 if (bond.coupon_rate == 0.0 or bond.coupon_frequency == 0) else 0.0
    sec_idx = float(SECTOR_TO_IDX.get(bond.sector, len(KNOWN_SECTORS)))

    return np.array(
        [
            float(comp_spread_bps),
            float(comp_dispersion_bps),
            float(np.log1p(max(n_eff, 0.0))),
            float(np.log1p(max(days_stale, 0.0))),
            rating_num,
            seniority_num,
            float(max(tenor_years, 0.0)),
            float(np.log1p(max(tenor_years, 0.0))),
            float(bond.coupon_rate * 100.0),
            is_zero,
            float(np.log1p(max(bond.issue_size_cr, 0.0))),
            1.0 if bond.is_callable else 0.0,
            1.0 if bond.listed else 0.0,
            sec_idx,
        ],
        dtype=np.float64,
    )


def build_feature_matrix(
    bonds: Sequence[BondInstrument],
    valuation_dates: Sequence[date],
    pricer_comps: ComparableMatrixPricer,
    exclude_same_bond: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build (X, comp_spread, comp_dispersion, n_eff, days_stale) for a batch of bonds."""
    n = len(bonds)
    x_mat = np.empty((n, len(FEATURE_NAMES)), dtype=np.float64)
    comp_spread = np.empty(n, dtype=np.float64)
    comp_disp = np.empty(n, dtype=np.float64)
    n_eff = np.empty(n, dtype=np.float64)
    days_stale = np.empty(n, dtype=np.float64)

    for i, (bond, val_date) in enumerate(zip(bonds, valuation_dates)):
        tenor = max(year_fraction(val_date, bond.maturity_date, bond.day_count), 1e-4)
        est = pricer_comps.estimate_bond(
            bond=bond,
            valuation_date=val_date,
            tenor_years=tenor,
            exclude_same_bond=exclude_same_bond,
        )
        comp_spread[i] = est.comp_spread_bps
        comp_disp[i] = est.comp_dispersion_bps
        n_eff[i] = est.n_eff
        days_stale[i] = est.days_stale
        x_mat[i] = build_feature_row(
            bond=bond,
            valuation_date=val_date,
            comp_spread_bps=est.comp_spread_bps,
            comp_dispersion_bps=est.comp_dispersion_bps,
            n_eff=est.n_eff,
            days_stale=est.days_stale,
            tenor_years=tenor,
        )

    return x_mat, comp_spread, comp_disp, n_eff, days_stale


class HybridSpreadModel:
    """Stateless, thread-safe LightGBM Quantile ensemble + Ridge regression baseline."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = int(random_state)
        self._boosters: Dict[float, lgb.Booster] = {}
        self._ridge_scaler = StandardScaler()
        self._ridge = Ridge(alpha=15.0)
        self._fitted = False

    def fit(self, x_train: np.ndarray, y_spread_bps: np.ndarray) -> "HybridSpreadModel":
        """Fit LightGBM quantile models (q=0.05..0.95) and Ridge baseline."""
        x_clean = np.asarray(x_train, dtype=np.float64)
        y_clean = np.asarray(y_spread_bps, dtype=np.float64)

        self._boosters.clear()
        for idx, q in enumerate(QUANTILES):
            reg = lgb.LGBMRegressor(
                objective="quantile",
                alpha=q,
                n_estimators=160,
                learning_rate=0.05,
                num_leaves=31,
                min_child_samples=20,
                subsample=0.85,
                subsample_freq=1,
                colsample_bytree=0.85,
                reg_alpha=0.5,
                reg_lambda=1.0,
                random_state=self.random_state + idx,
                n_jobs=1,
                verbose=-1,
            )
            reg.fit(x_clean, y_clean)
            # Extract underlying Booster with num_threads=1 for fast lock-free inference
            self._boosters[q] = reg.booster_

        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            x_scaled = self._ridge_scaler.fit_transform(x_clean)
            self._ridge.fit(x_scaled, y_clean)
        self._fitted = True
        return self

    def predict_quantiles(self, x_features: np.ndarray) -> np.ndarray:
        """Predict raw sorted quantiles shape (n, 5) for [0.05, 0.25, 0.50, 0.75, 0.95]."""
        if not self._fitted:
            raise RuntimeError("HybridSpreadModel must be fitted before calling predict_quantiles")

        x_arr = np.atleast_2d(np.asarray(x_features, dtype=np.float64))
        n = x_arr.shape[0]
        preds = np.empty((n, len(QUANTILES)), dtype=np.float64)
        for j, q in enumerate(QUANTILES):
            preds[:, j] = self._boosters[q].predict(x_arr, num_threads=1)

        # Enforce non-negative and non-crossing raw quantiles
        preds = np.maximum(preds, 0.0)
        preds = np.sort(preds, axis=1)
        return preds

    def predict_ridge(self, x_features: np.ndarray) -> np.ndarray:
        """Predict point credit spread (bps) using the Ridge ablation baseline."""
        if not self._fitted:
            raise RuntimeError("HybridSpreadModel must be fitted before calling predict_ridge")

        x_arr = np.atleast_2d(np.asarray(x_features, dtype=np.float64))
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            x_scaled = self._ridge_scaler.transform(x_arr)
            preds = self._ridge.predict(x_scaled)
        return np.maximum(preds, 0.0)
