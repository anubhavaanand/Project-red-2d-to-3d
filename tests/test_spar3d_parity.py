"""Unit tests for SPAR3D parity & robustness helpers (#382, #387, #396)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

ENGINE = Path(__file__).parent.parent / "src" / "engines" / "spar3d_engine.py"
RUNNER = Path(__file__).parent.parent / "src" / "evaluation" / "benchmark_runner.py"
COMMON_RUNNER = Path(__file__).parent.parent / "src" / "runners" / "common.py"


def _load_helpers():
    import functools

    tree = ast.parse(ENGINE.read_text())
    wanted = {"_deterministic_float32_to_uint8_np", "_wrap_dynamic_eval"}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    ns = {"np": np, "functools": functools, "Any": object}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(ENGINE), "exec"), ns)
    return ns["_deterministic_float32_to_uint8_np"], ns["_wrap_dynamic_eval"]


class TestDeterministicTextureRounding:
    def test_deterministic_and_uint8_output(self):
        fn, _ = _load_helpers()
        arr = np.array([-0.1, 0.0, 0.5, 1.0, 1.2], dtype=np.float32)
        out1 = fn(arr, dither=True, dither_mask=np.ones_like(arr))
        out2 = fn(arr, dither=False)
        assert out1.dtype == np.uint8
        assert np.array_equal(out1, out2)
        assert out1.tolist() == [0, 0, 128, 255, 255]


class TestDynamicLowVramEvalHook:
    def test_wraps_dynamic_submodule_loaders(self):
        _, wrap = _load_helpers()

        class FakeModel:
            def __init__(self):
                self.training = False
                self.loaded = []

            def eval(self):
                self.training = False
                for sub in self.loaded:
                    sub.training = False
                return self

            def _load_pdiff_modules(self):
                sub = type("Sub", (), {"training": True})()
                self.loaded.append(sub)
                self.training = True
                return sub

            def _load_main_modules(self):
                sub = type("Sub", (), {"training": True})()
                self.loaded.append(sub)
                return sub

            def _load_estimator_modules(self):
                sub = type("Sub", (), {"training": True})()
                self.loaded.append(sub)
                return sub

        m = wrap(FakeModel())
        # Idempotent re-wrap
        wrap(m)

        s1 = m._load_pdiff_modules()
        assert not m.training
        assert not s1.training

        s2 = m._load_main_modules()
        assert not s2.training

        s3 = m._load_estimator_modules()
        assert not s3.training


class TestSourceContracts:
    def test_bg_backend_wired_through_runner_and_common(self):
        runner_src = RUNNER.read_text()
        assert 'bg_backend: str = "rembg"' in runner_src
        assert "BackgroundRemover(backend=bg_backend)" in runner_src

        common_src = COMMON_RUNNER.read_text()
        assert '"--bg-backend"' in common_src
        assert 'bg_backend=getattr(args, "bg_backend", "rembg")' in common_src

    def test_predict_wraps_run_image_with_compat_shims(self):
        engine_src = ENGINE.read_text()
        assert "with spar3d_compat_shims(), amp_ctx:" in engine_src
