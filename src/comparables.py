"""Vectorised similarity-weighted comparable matrix pricing with MAD outlier rejection."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Dict, Sequence, Tuple
import numpy as np

from src.schemas import (
    BondInstrument,
    MarketTrade,
    RATING_TO_INT,
    SENIORITY_TO_INT,
)

# Rating-based fallback prior spreads (bps) for extreme cold-start cases with zero comps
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


@dataclass(frozen=True)
class ComparableEstimate:
    """Summary statistics from similarity-weighted comparable trades."""

    comp_spread_bps: float
    comp_dispersion_bps: float
    n_eff: float
    days_stale: float
    n_inliers: int
    n_rejected_outliers: int


class ComparableMatrixPricer:
    """Thread-safe, causally strict comparable matrix pricing engine."""

    def __init__(
        self,
        trades: Sequence[MarketTrade],
        lambda_stale: float = 0.025,
        top_k: int = 45,
        mad_z_thresh: float = 3.5,
    ) -> None:
        self.lambda_stale = float(lambda_stale)
        self.top_k = int(top_k)
        self.mad_z_thresh = float(mad_z_thresh)

        n = len(trades)
        self.n_trades = n
        if n == 0:
            self._ord = np.empty(0, dtype=np.int64)
            self._rat = np.empty(0, dtype=np.int32)
            self._log_ten = np.empty(0, dtype=np.float64)
            self._sec = np.empty(0, dtype=np.int32)
            self._sen = np.empty(0, dtype=np.int32)
            self._iss = np.empty(0, dtype=np.int32)
            self._bond = np.empty(0, dtype=np.int32)
            self._spread = np.empty(0, dtype=np.float64)
            self._sector_vocab: Dict[str, int] = {}
            self._issuer_vocab: Dict[str, int] = {}
            self._bond_vocab: Dict[str, int] = {}
            return

        sector_vocab: Dict[str, int] = {}
        issuer_vocab: Dict[str, int] = {}
        bond_vocab: Dict[str, int] = {}

        ord_arr = np.empty(n, dtype=np.int64)
        rat_arr = np.empty(n, dtype=np.int32)
        ten_arr = np.empty(n, dtype=np.float64)
        sec_arr = np.empty(n, dtype=np.int32)
        sen_arr = np.empty(n, dtype=np.int32)
        iss_arr = np.empty(n, dtype=np.int32)
        bond_arr = np.empty(n, dtype=np.int32)
        spr_arr = np.empty(n, dtype=np.float64)

        for i, tr in enumerate(trades):
            ord_arr[i] = tr.trade_date.toordinal()
            rat_arr[i] = RATING_TO_INT[tr.rating]
            ten_arr[i] = np.log1p(tr.tenor_at_trade)
            sec_arr[i] = sector_vocab.setdefault(tr.sector, len(sector_vocab))
            sen_arr[i] = SENIORITY_TO_INT[tr.seniority]
            iss_arr[i] = issuer_vocab.setdefault(tr.issuer_id, len(issuer_vocab))
            bond_arr[i] = bond_vocab.setdefault(tr.bond_id, len(bond_vocab))
            spr_arr[i] = tr.credit_spread_bps

        # Store read-only contiguous NumPy buffers for thread-safe lock-free reads
        self._ord = ord_arr
        self._rat = rat_arr
        self._log_ten = ten_arr
        self._sec = sec_arr
        self._sen = sen_arr
        self._iss = iss_arr
        self._bond = bond_arr
        self._spread = spr_arr
        self._sector_vocab = sector_vocab
        self._issuer_vocab = issuer_vocab
        self._bond_vocab = bond_vocab

        for arr in (
            self._ord,
            self._rat,
            self._log_ten,
            self._sec,
            self._sen,
            self._iss,
            self._bond,
            self._spread,
        ):
            arr.setflags(write=False)

    def estimate_bond(
        self,
        bond: BondInstrument,
        valuation_date: date,
        tenor_years: float,
        exclude_same_bond: bool = True,
    ) -> ComparableEstimate:
        """Compute causally strict, outlier-clipped comparable spread summary for one bond."""
        r_b = RATING_TO_INT[bond.rating]
        prior = RATING_PRIOR_SPREAD_BPS[r_b] + 2.5 * max(tenor_years - 3.0, 0.0)

        if self.n_trades == 0:
            days_stale = float(bond.days_stale) if bond.days_stale is not None else 180.0
            return ComparableEstimate(
                comp_spread_bps=prior,
                comp_dispersion_bps=35.0,
                n_eff=0.0,
                days_stale=days_stale,
                n_inliers=0,
                n_rejected_outliers=0,
            )

        val_ord = valuation_date.toordinal()
        bond_idx = self._bond_vocab.get(bond.bond_id, -1)
        iss_idx = self._issuer_vocab.get(bond.issuer_id, -1)
        sec_idx = self._sector_vocab.get(bond.sector, -1)
        sen_idx = SENIORITY_TO_INT[bond.seniority]

        # Own prior trade staleness (strictly before valuation_date)
        if bond.days_stale is not None:
            days_stale = float(bond.days_stale)
        elif bond_idx >= 0:
            own_prior = (self._bond == bond_idx) & (self._ord < val_ord)
            if np.any(own_prior):
                days_stale = float(val_ord - int(np.max(self._ord[own_prior])))
            else:
                days_stale = 180.0
        else:
            days_stale = 180.0

        # Strict temporal causality: never use future trades or target bond's own trades
        causal_mask = self._ord < val_ord
        if exclude_same_bond and bond_idx >= 0:
            causal_mask = causal_mask & (self._bond != bond_idx)

        # Restrict to local rating neighborhood (+/- 3 notches) when available
        rat_diff = np.abs(self._rat - r_b)
        local_mask = causal_mask & (rat_diff <= 3)
        if not np.any(local_mask):
            local_mask = causal_mask

        if not np.any(local_mask):
            return ComparableEstimate(
                comp_spread_bps=prior,
                comp_dispersion_bps=35.0,
                n_eff=0.0,
                days_stale=days_stale,
                n_inliers=0,
                n_rejected_outliers=0,
            )

        idx_pool = np.flatnonzero(local_mask)
        d_rat = np.abs(self._rat[idx_pool] - r_b).astype(np.float64)
        d_ten = np.abs(self._log_ten[idx_pool] - np.log1p(max(tenor_years, 0.0)))
        w_rat = np.exp(-0.5 * (d_rat / 1.5) ** 2)
        w_ten = np.exp(-0.5 * (d_ten / 0.45) ** 2)
        w_sec = np.where(self._sec[idx_pool] == sec_idx, 1.0, 0.45) if sec_idx >= 0 else 0.45
        w_sen = np.where(self._sen[idx_pool] == sen_idx, 1.0, 0.50)
        w_iss = np.where(self._iss[idx_pool] == iss_idx, 1.6, 1.0) if iss_idx >= 0 else 1.0
        stale_pool = np.maximum(val_ord - self._ord[idx_pool], 1).astype(np.float64)
        w_stale = np.exp(-self.lambda_stale * stale_pool)

        weights = w_rat * w_ten * w_sec * w_sen * w_iss * w_stale
        spreads = self._spread[idx_pool]

        # Select top-K most relevant trades in O(N)
        if len(weights) > self.top_k:
            top_idx = np.argpartition(weights, -self.top_k)[-self.top_k :]
            weights = weights[top_idx]
            spreads = spreads[top_idx]

        # MAD-based robust outlier clipping to reject fat-finger trades (+500bps errors)
        if len(spreads) >= 3:
            med = float(np.median(spreads))
            mad = float(np.median(np.abs(spreads - med)))
            sigma_mad = max(1.4826 * mad, 8.0)
            limit = max(self.mad_z_thresh * sigma_mad, 40.0)
            inlier_mask = (np.abs(spreads - med) <= limit) & (spreads >= 0.0)
        else:
            inlier_mask = (spreads >= 0.0) & (spreads <= max(prior * 3.0, 900.0))

        n_rejected = int(len(spreads) - int(np.sum(inlier_mask)))
        if not np.any(inlier_mask):
            return ComparableEstimate(
                comp_spread_bps=prior,
                comp_dispersion_bps=35.0,
                n_eff=0.0,
                days_stale=days_stale,
                n_inliers=0,
                n_rejected_outliers=n_rejected,
            )

        w_in = weights[inlier_mask]
        s_in = spreads[inlier_mask]

        # Guard against zero total weight from extreme staleness
        w_sum = float(np.sum(w_in))
        if w_sum <= 1e-12:
            w_in = np.ones_like(s_in)
            w_sum = float(np.sum(w_in))

        w_norm = w_in / w_sum
        comp_spread = float(np.sum(w_norm * s_in))
        var = float(np.sum(w_norm * (s_in - comp_spread) ** 2))
        dispersion = float(np.sqrt(max(var, 0.0)))
        if len(s_in) < 2:
            dispersion = max(dispersion, 20.0)
        else:
            dispersion = max(dispersion, 4.0)

        w_sq_sum = float(np.sum(w_in * w_in))
        n_eff = float((w_sum * w_sum) / max(w_sq_sum, 1e-18))

        return ComparableEstimate(
            comp_spread_bps=max(comp_spread, 0.0),
            comp_dispersion_bps=dispersion,
            n_eff=n_eff,
            days_stale=days_stale,
            n_inliers=int(len(s_in)),
            n_rejected_outliers=n_rejected,
        )

    def estimate_batch(
        self,
        bonds: Sequence[BondInstrument],
        valuation_date: date,
        tenors: Sequence[float],
        exclude_same_bond: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Estimate comparable arrays (spread, dispersion, n_eff, days_stale) for a batch."""
        n = len(bonds)
        comp_spread = np.empty(n, dtype=np.float64)
        comp_disp = np.empty(n, dtype=np.float64)
        n_eff = np.empty(n, dtype=np.float64)
        days_stale = np.empty(n, dtype=np.float64)

        for i, (bond, ten) in enumerate(zip(bonds, tenors)):
            est = self.estimate_bond(
                bond=bond,
                valuation_date=valuation_date,
                tenor_years=ten,
                exclude_same_bond=exclude_same_bond,
            )
            comp_spread[i] = est.comp_spread_bps
            comp_disp[i] = est.comp_dispersion_bps
            n_eff[i] = est.n_eff
            days_stale[i] = est.days_stale

        return comp_spread, comp_disp, n_eff, days_stale
