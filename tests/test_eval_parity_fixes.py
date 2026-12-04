"""Tests for #384 (EVAL-02 gate) and #398 (SSIM + F-Score empty-cloud guard)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from src.evaluation.f_score import compute_f_score
from src.evaluation.psnr_lpips import compute_ssim

RUNNER = Path(__file__).parent.parent / "src" / "evaluation" / "benchmark_runner.py"


class TestFScoreEmptyGuard:
    def test_empty_cloud_raises_value_error(self):
        pts = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
        with pytest.raises(ValueError, match="F-Score is undefined for an empty cloud"):
            compute_f_score(np.zeros((0, 3), dtype=np.float32), pts)
        with pytest.raises(ValueError, match="F-Score is undefined for an empty cloud"):
            compute_f_score(pts, np.zeros((0, 3), dtype=np.float32))


class TestComputeSsim:
    def test_identical_images_return_one(self):
        rng = np.random.default_rng(7)
        img = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
        assert compute_ssim(img, img) == pytest.approx(1.0, abs=1e-5)

    def test_unit_float_images_handled(self):
        rng = np.random.default_rng(7)
        img = rng.random((64, 64, 3), dtype=np.float32)
        assert compute_ssim(img, img) == pytest.approx(1.0, abs=1e-5)


class TestEval02Gate:
    def test_protocol_defaults_restore_cd_optimal_alignment(self):
        src = RUNNER.read_text(encoding="utf-8")
        tree = ast.parse(src)
        cls = next(
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ProtocolConfig"
        )
        ns = {"dataclass": __import__("dataclasses").dataclass}
        exec(compile(ast.Module(body=[cls], type_ignores=[]), str(RUNNER), "exec"), ns)
        cfg = ns["ProtocolConfig"]()
        assert cfg.use_vis_transform_for_metrics is False
        assert cfg.include_input_view_metrics is False
        assert "best_R = R_total" in src
        assert "best_t = t_total" in src
        assert "protocol.use_vis_transform_for_metrics" in src
