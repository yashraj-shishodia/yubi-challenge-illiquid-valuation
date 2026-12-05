"""Adversarial stress tests, temporal causality, and concurrency determinism."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
import json
import math
from pathlib import Path
import tempfile
import numpy as np
import pytest

from src.cli import load_bonds_from_csv, load_bonds_from_file, run_score_mode
from src.comparables import ComparableMatrixPricer
from src.curve import default_indian_gsec_curve
from src.data_generator import generate_market_dataset
from src.evaluator import train_and_calibrate_engine
from src.schemas import BondInstrument, MarketTrade


@pytest.fixture(scope="module")
def trained_bundle():
    return train_and_calibrate_engine(seed=42)


def test_mad_outlier_clipping_resists_fat_finger_trades() -> None:
    """Injecting 10% +500bps fat-finger corruptions must not corrupt comparable spread."""
    rng = np.random.default_rng(7)
    base_date = date(2025, 6, 1)
    clean_trades = []
    for i in range(40):
        clean_trades.append(
            MarketTrade(
                trade_id=f"C_{i}",
                bond_id=f"COMP_{i % 10}",
                issuer_id=f"ISS_C_{i % 5}",
                trade_date=base_date - timedelta(days=int(rng.integers(1, 25))),
                rating="AA",
                sector="NBFC",
                seniority="Senior Unsecured",
                tenor_at_trade=5.0 + float(rng.uniform(-0.8, 0.8)),
                coupon_rate=0.082,
                ytm=0.082,
                sovereign_zero_rate=0.070,
                credit_spread_bps=120.0 + float(rng.normal(0.0, 6.0)),
                trade_size_cr=30.0,
            )
        )

    # Corrupt 4 of the 40 trades (10%) with +500 bps fat-finger spikes
    corrupted_trades = list(clean_trades)
    for idx in (2, 11, 24, 35):
        t = corrupted_trades[idx]
        corrupted_trades[idx] = t.model_copy(update={"credit_spread_bps": t.credit_spread_bps + 500.0})

    target = BondInstrument(
        bond_id="TARGET_CLEAN",
        issuer_id="UNSEEN_ISS",
        rating="AA",
        sector="NBFC",
        seniority="Senior Unsecured",
        issue_date=date(2022, 1, 1),
        maturity_date=date(2030, 6, 1),
        coupon_rate=0.082,
        coupon_frequency=2,
        day_count="ACT/365F",
    )

    est_clean = ComparableMatrixPricer(clean_trades).estimate_bond(target, base_date, 5.0)
    est_corrupt = ComparableMatrixPricer(corrupted_trades).estimate_bond(target, base_date, 5.0)

    assert est_corrupt.n_rejected_outliers >= 4
    assert abs(est_corrupt.comp_spread_bps - est_clean.comp_spread_bps) < 5.0
    assert est_corrupt.comp_dispersion_bps < 25.0


def test_strict_temporal_causality_no_future_or_self_leakage(trained_bundle) -> None:
    """Future trades and target bond's own trade must never alter comparable features."""
    ds = trained_bundle.dataset
    val_date = date(2025, 10, 15)
    target = ds.test_obs[0].bond

    pricer_base = ComparableMatrixPricer(ds.historical_trades)
    est_base = pricer_base.estimate_bond(target, val_date, 5.0, exclude_same_bond=True)

    # Inject future trades and a wild trade on the target bond itself
    augmented_trades = list(ds.historical_trades) + [
        MarketTrade(
            trade_id="LEAK_FUTURE",
            bond_id="OTHER_BOND",
            issuer_id="ISS_001",
            trade_date=val_date + timedelta(days=5),
            rating=target.rating,
            sector=target.sector,
            seniority=target.seniority,
            tenor_at_trade=5.0,
            coupon_rate=0.08,
            ytm=0.14,
            sovereign_zero_rate=0.07,
            credit_spread_bps=999.0,
        ),
        MarketTrade(
            trade_id="LEAK_SELF",
            bond_id=target.bond_id,
            issuer_id=target.issuer_id,
            trade_date=val_date - timedelta(days=1),
            rating=target.rating,
            sector=target.sector,
            seniority=target.seniority,
            tenor_at_trade=5.0,
            coupon_rate=0.08,
            ytm=0.14,
            sovereign_zero_rate=0.07,
            credit_spread_bps=888.0,
        ),
    ]
    pricer_aug = ComparableMatrixPricer(augmented_trades)
    est_aug = pricer_aug.estimate_bond(target, val_date, 5.0, exclude_same_bond=True)

    assert est_aug.comp_spread_bps == est_base.comp_spread_bps
    assert est_aug.comp_dispersion_bps == est_base.comp_dispersion_bps
    assert est_aug.n_eff == est_base.n_eff


def test_adversarial_edge_cases_and_300bps_shock(trained_bundle) -> None:
    """Cold-start, missing CSV fields, zero-coupon, inverted curve, +300bps shock => zero NaNs."""
    engine = trained_bundle.engine
    val_date = trained_bundle.dataset.valuation_date
    inverted_shocked_curve = default_indian_gsec_curve(regime_shift_bps=300.0, shape="inverted")

    unseen_bonds = load_bonds_from_csv(Path("samples/unseen_bonds.csv"))
    assert len(unseen_bonds) == 25

    outputs = engine.value_batch(unseen_bonds, val_date, inverted_shocked_curve)
    assert len(outputs) == 25
    for out in outputs:
        assert math.isfinite(out.clean_price) and out.clean_price > 0.0
        assert math.isfinite(out.dirty_price) and out.dirty_price >= out.clean_price
        assert out.credit_spread_bps >= 0.0
        assert 0.0 <= out.confidence_score <= 100.0
        for key in ("50", "80", "90", "95"):
            sp = out.spread_intervals_bps[key]
            px = out.price_intervals[key]
            assert 0.0 <= sp.low <= out.credit_spread_bps <= sp.high
            assert px.low <= out.clean_price <= px.high


def test_multithreaded_bit_exact_determinism(trained_bundle) -> None:
    """8-thread concurrent valuation must yield bit-exact outputs vs single-threaded run."""
    engine = trained_bundle.engine
    curve = trained_bundle.dataset.curve
    val_date = trained_bundle.dataset.valuation_date
    bonds = [obs.bond for obs in trained_bundle.dataset.test_obs[:64]]

    single_results = [
        engine.value_bond(b, val_date, curve, exclude_same_bond=True).model_dump()
        for b in bonds
    ]

    with ThreadPoolExecutor(max_workers=8) as pool:
        concurrent_results = list(
            pool.map(
                lambda b: engine.value_bond(b, val_date, curve, exclude_same_bond=True).model_dump(),
                bonds,
            )
        )

    assert concurrent_results == single_results


def test_empty_comparable_tape_and_json_cli_scoring() -> None:
    """Empty trade tape must remain finite, and JSON external scoring must work cleanly."""
    empty_pricer = ComparableMatrixPricer([])
    target = BondInstrument(
        bond_id="EMPTY_TAPE_BOND",
        issuer_id="UNSEEN",
        rating="A",
        sector="Power",
        seniority="Senior Unsecured",
        issue_date=date(2023, 1, 1),
        maturity_date=date(2028, 1, 1),
        coupon_rate=0.09,
        coupon_frequency=2,
    )
    est = empty_pricer.estimate_bond(target, date(2025, 12, 27), 2.0)
    assert est.comp_spread_bps == 0.0
    assert est.n_eff == 0.0
    assert est.days_stale == 180.0

    # Verify JSON input scoring works end-to-end
    sample_json = [
        {
            "bond_id": "JSON_EXT_01",
            "issuer_id": "COLD_JSON_ISS",
            "rating": "AA-",
            "sector": "NBFC",
            "issue_date": "2023-04-01",
            "maturity_date": "2029-04-01",
            "coupon_rate": 0.088,
            "coupon_frequency": 2,
            "days_stale": 95,
        }
    ]
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = Path(tmpdir) / "ext_bonds.json"
        out_path = Path(tmpdir) / "ext_out.json"
        in_path.write_text(json.dumps(sample_json), encoding="utf-8")
        loaded = load_bonds_from_file(in_path)
        assert len(loaded) == 1
        outputs = run_score_mode(in_path, out_path, seed=42)
        assert len(outputs) == 1
        assert out_path.exists()
        assert math.isfinite(outputs[0].clean_price)
        assert outputs[0].credit_spread_bps >= 0.0
