"""Command-line interface for benchmark execution and external bond scoring."""

from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd

from src.evaluator import (
    print_benchmark_summary,
    run_full_benchmark,
    train_and_calibrate_engine,
)
from src.report_ui import generate_dashboard_html
from src.schemas import BondInstrument, ValuationOutput


def _parse_bool(value: Any, default: bool = False) -> bool:
    """Safely parse optional CSV boolean values."""
    if pd.isna(value):
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("true", "1", "yes", "y"):
        return True
    if text in ("false", "0", "no", "n"):
        return False
    return default


def load_bonds_from_csv(csv_path: Path) -> List[BondInstrument]:
    """Load and validate arbitrary external bond rows from CSV into BondInstrument models."""
    df = pd.read_csv(csv_path)
    return _parse_bond_records(df.to_dict(orient="records"))


def load_bonds_from_file(input_path: Path) -> List[BondInstrument]:
    """Load and validate external bond instruments from CSV or JSON."""
    if input_path.suffix.lower() == ".json":
        raw = json.loads(input_path.read_text(encoding="utf-8"))
        records = raw["bonds"] if isinstance(raw, dict) and "bonds" in raw else raw
        if not isinstance(records, list):
            raise ValueError("JSON input must be a list of bond records or {'bonds': [...]}")
        return _parse_bond_records(records)
    return load_bonds_from_csv(input_path)


def _parse_bond_records(records: List[Dict[str, Any]]) -> List[BondInstrument]:
    """Parse raw dictionary records into validated BondInstrument models."""
    bonds: List[BondInstrument] = []
    for row in records:
        issue_size = row.get("issue_size_cr")
        days_stale = row.get("days_stale")
        face_val = row.get("face_value")
        freq = row.get("coupon_frequency")
        is_null = lambda v: v is None or (isinstance(v, float) and pd.isna(v))
        payload: Dict[str, Any] = {
            "bond_id": str(row["bond_id"]).strip(),
            "issuer_id": str(row["issuer_id"]).strip(),
            "rating": str(row["rating"]).strip(),
            "sector": str(row["sector"]).strip(),
            "seniority": (
                str(row["seniority"]).strip()
                if not is_null(row.get("seniority"))
                else "Senior Unsecured"
            ),
            "issue_date": date.fromisoformat(str(row["issue_date"]).strip()),
            "maturity_date": date.fromisoformat(str(row["maturity_date"]).strip()),
            "coupon_rate": float(row["coupon_rate"]),
            "coupon_frequency": int(freq) if not is_null(freq) else 2,
            "day_count": (
                str(row["day_count"]).strip()
                if not is_null(row.get("day_count"))
                else "ACT/365F"
            ),
            "face_value": float(face_val) if not is_null(face_val) else 100.0,
            "issue_size_cr": float(issue_size) if not is_null(issue_size) else 500.0,
            "is_callable": _parse_bool(row.get("is_callable"), default=False),
            "listed": _parse_bool(row.get("listed"), default=True),
            "days_stale": float(days_stale) if not is_null(days_stale) else None,
        }
        bonds.append(BondInstrument.model_validate(payload))
    return bonds


def run_score_mode(
    input_file: Path,
    output_file: Path,
    seed: int = 42,
    valuation_date_str: Optional[str] = None,
) -> List[ValuationOutput]:
    """Score external unseen CSV/JSON instruments and write validated ValuationOutput JSON."""
    trained = train_and_calibrate_engine(seed=seed)
    bonds = load_bonds_from_file(input_file)
    val_date = (
        date.fromisoformat(valuation_date_str)
        if valuation_date_str
        else trained.dataset.valuation_date
    )
    outputs = trained.engine.value_batch(
        bonds=bonds,
        valuation_date=val_date,
        curve=trained.dataset.curve,
        exclude_same_bond=True,
    )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    serialized = [o.model_dump(mode="json") for o in outputs]
    output_file.write_text(json.dumps(serialized, indent=2), encoding="utf-8")

    print(f"\nScored {len(outputs)} unseen instruments as of {val_date.isoformat()} -> {output_file}")
    print(
        f"{'Bond ID':<12} {'Clean Px':>9} {'90% Price Int':>19} "
        f"{'Spread':>8} {'Conf':>6} {'Stale(d)':>8}"
    )
    for o in outputs:
        p90 = o.price_intervals["90"]
        print(
            f"{o.bond_id:<12} {o.clean_price:>9.3f} "
            f"[{p90.low:>7.2f}, {p90.high:>7.2f}] "
            f"{o.credit_spread_bps:>7.1f}b {o.confidence_score:>6.1f} "
            f"{o.uncertainty.days_stale:>8.1f}"
        )
    return outputs


def main() -> None:
    """Parse CLI arguments and dispatch benchmark or external scoring mode."""
    parser = argparse.ArgumentParser(
        description="Yubi Illiquid Asset Valuation & Scaled CQR Calibration CLI"
    )
    parser.add_argument(
        "--mode",
        choices=["benchmark", "score"],
        default="benchmark",
        help="Execution mode: full benchmark or external CSV scoring",
    )
    parser.add_argument(
        "--input-file",
        type=Path,
        default=Path("samples/unseen_bonds.csv"),
        help="Input CSV path for --mode score",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=Path("artifacts/unseen_predictions.json"),
        help="Output JSON path for --mode score",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed",
    )
    parser.add_argument(
        "--valuation-date",
        type=str,
        default=None,
        help="Optional valuation date YYYY-MM-DD for --mode score",
    )
    args = parser.parse_args()

    if args.mode == "benchmark":
        report, outputs, bond_meta = run_full_benchmark(
            seed=args.seed,
            output_json=Path("artifacts/benchmark_report.json"),
        )
        dash_path = generate_dashboard_html(
            report=report,
            outputs=outputs,
            output_path=Path("artifacts/valuation_dashboard.html"),
            bond_metadata=bond_meta,
        )
        print_benchmark_summary(report)
        print(f"Artifacts saved:\n  - artifacts/benchmark_report.json\n  - {dash_path}")
    else:
        run_score_mode(
            input_file=args.input_file,
            output_file=args.output_file,
            seed=args.seed,
            valuation_date_str=args.valuation_date,
        )


if __name__ == "__main__":
    main()
