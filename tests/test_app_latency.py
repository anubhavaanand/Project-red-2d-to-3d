"""Unit tests for APP-10 latency separation in app.py."""

from pathlib import Path

APP_PY = Path(__file__).parent.parent / "app.py"


def _src_has(patterns):
    src = APP_PY.read_text()
    return all(p in src for p in patterns)


class TestLatencySeparation:
    def test_total_latency_covers_load_pre_inf(self):
        """total_latency must include engine load + preprocessing + inference."""
        assert _src_has(
            [
                "total_latency = load_latency + pre_latency + inf_latency",
                "load_latency = time.time() - t_load",
                "pre_latency = t_load - t_pre",
                "inf_latency = time.time() - t_inf",
            ]
        )

    def test_status_message_reports_all_components(self):
        src = APP_PY.read_text()
        assert "pre: {pre_latency:.1f}s" in src
        assert "inf: {inf_latency:.1f}s" in src
        assert "load: {load_latency:.1f}s" in src

    def test_no_leftover_single_latency_var(self):
        src = APP_PY.read_text()
        assert "latency = time.time() - t0" not in src
