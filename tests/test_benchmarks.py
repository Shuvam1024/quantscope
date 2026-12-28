import json

import pytest

from quantscope.benchmarks import BenchmarkResult, run_benchmark


@pytest.fixture(scope="module")
def mlp_result() -> BenchmarkResult:
    return run_benchmark("mlp", small=True, target_ratios=(4.0, 5.0), frontier_points=6)


def test_benchmark_structure(mlp_result: BenchmarkResult) -> None:
    r = mlp_result
    assert r.benchmark == "mlp"
    assert set(r.frontier) == {"plain", "smoothquant"}
    assert 2 <= len(r.frontier["plain"]) <= 6
    # 2 option sets x 2 ratios x (dp, greedy)
    assert len(r.targets) == 8
    assert {t.method for t in r.targets} == {"dp", "greedy"}
    assert "none" in r.smoothquant_sweep and "0.5" in r.smoothquant_sweep
    assert r.policy.metadata["target_compression_ratio"] == 5.0
    assert "measured_output_sqnr_db" in r.policy.metadata


def test_targets_respect_budget(mlp_result: BenchmarkResult) -> None:
    for t in mlp_result.targets:
        assert t.compression_ratio >= 3.999
        assert 0 <= t.high_precision_param_frac <= 1


def test_frontier_is_ordered(mlp_result: BenchmarkResult) -> None:
    for points in mlp_result.frontier.values():
        bits = [p.avg_bits for p in points]
        assert bits == sorted(bits)
        predicted = [p.predicted_sqnr for p in points]
        assert predicted == sorted(predicted)


def test_benchmark_serializes(mlp_result: BenchmarkResult, tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = mlp_result.save(tmp_path / "bench.json")
    data = json.loads(path.read_text())
    assert data["benchmark"] == "mlp"
    assert data["policy"]["quantscope_policy"] == 1
    summary = mlp_result.summary()
    assert summary["layers"] == 4
    assert summary["mixed_5x_sqnr"] is not None
