"""Systems latency, throughput, and end-to-end runtime performance tests."""

from __future__ import annotations

from pathlib import Path
import tempfile
import time
import numpy as np

from src.evaluator import run_full_benchmark, train_and_calibrate_engine


def test_single_bond_latency_and_batch_throughput() -> None:
    """Verify p99 single-bond latency < 10 ms and batch throughput > 500 bonds/sec."""
    trained = train_and_calibrate_engine(seed=42)
    engine = trained.engine
    curve = trained.dataset.curve
    val_date = trained.dataset.valuation_date
    test_bonds = [o.bond for o in trained.dataset.test_obs]

    # Warm-up call
    engine.value_bond(test_bonds[0], val_date, curve)

    latencies_ms = []
    for bond in test_bonds[:150]:
        t0 = time.perf_counter()
        engine.value_bond(bond, val_date, curve)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    p99_ms = float(np.percentile(latencies_ms, 99))
    assert p99_ms < 10.0, f"Single-bond p99 latency {p99_ms:.2f}ms exceeded 10ms"

    batch = (test_bonds * 3)[:600]
    t_b0 = time.perf_counter()
    engine.value_batch(batch, val_date, curve)
    elapsed = max(time.perf_counter() - t_b0, 1e-9)
    throughput = len(batch) / elapsed
    assert throughput > 500.0, f"Batch throughput {throughput:.1f} bonds/s below 500 bonds/s"


def test_full_benchmark_pipeline_runtime() -> None:
    """Full end-to-end train + calibrate + evaluate pipeline must finish well under 3 minutes."""
    with tempfile.TemporaryDirectory() as tmpdir:
        out_json = Path(tmpdir) / "benchmark.json"
        t0 = time.perf_counter()
        report, _, _ = run_full_benchmark(seed=42, output_json=out_json)
        elapsed = time.perf_counter() - t0
        assert out_json.exists()
        assert elapsed < 180.0
        assert report["systems_performance"]["total_runtime_sec"] < 180.0
