"""Unit tests for EVAL-19 preprocessing/total latency fields."""

from pathlib import Path

RUNNER_PY = Path(__file__).parent.parent / "src" / "evaluation" / "benchmark_runner.py"


def test_benchmark_runner_records_latency_breakdown():
    src = RUNNER_PY.read_text()
    assert '"latency_s": round(latency, 4)' in src
    assert '"preprocess_latency_s": round(preprocess_s, 4)' in src
    assert '"total_latency_s": round(total_s, 4)' in src
    assert "total_s = preprocess_s + latency" in src
