"""Tests for the detached single-engine benchmark runners (#390)."""

from __future__ import annotations

import os
import sys
from unittest.mock import MagicMock, patch

from src.runners import run_lgm, run_spar3d, run_trellis, run_triposr


class TestDetachedRunnerParsers:
    def test_triposr_defaults(self):
        args = run_triposr.build_parser().parse_args([])
        assert args.device == "cuda"
        assert args.surface_color_only is False
        assert args.bake_texture is False
        assert args.texture_resolution == 1024
        assert args.input_azimuth == 20.0
        assert args.input_elevation == 15.0
        assert args.eval_azimuth == 65.0
        assert args.eval_elevation == 15.0
        assert args.use_vis_transform_for_metrics is False
        assert args.include_input_view_metrics is False

    def test_lgm_defaults_and_options(self):
        args = run_lgm.build_parser().parse_args([])
        assert args.elevation is None  # defaults to input_elevation at runtime
        assert args.mv_guidance_scale == 5.0
        assert args.mv_steps == 30
        assert args.mesh_method == "proxy_mc"
        assert args.eval_gaussian_nvs is False

        args_uv = run_lgm.build_parser().parse_args(
            ["--mesh-method", "convert_nerf_uv", "--eval-gaussian-nvs", "--elevation", "0.0"]
        )
        assert args_uv.mesh_method == "convert_nerf_uv"
        assert args_uv.eval_gaussian_nvs is True
        assert args_uv.elevation == 0.0

    def test_trellis_defaults(self):
        args = run_trellis.build_parser().parse_args([])
        assert args.output_format == "mesh"
        assert args.sparse_steps == 12
        assert args.slat_steps == 12
        assert args.sparse_cfg == 7.5
        assert args.slat_cfg == 3.0
        assert args.bake_uv_texture is False
        assert args.no_staged_offload is False

    def test_spar3d_defaults_and_delight_flag(self):
        args = run_spar3d.build_parser().parse_args([])
        assert args.legacy_no_delight is False
        assert args.remesh == "none"
        assert args.remesh_vertex_count == -1
        assert args.autocast is False
        assert args.bg_backend == "rembg"

        args_legacy = run_spar3d.build_parser().parse_args(
            [
                "--legacy-no-delight",
                "--remesh",
                "triangle",
                "--remesh-vertex-count",
                "4000",
                "--autocast",
                "--bg-backend",
                "transparent_background",
            ]
        )
        assert args_legacy.legacy_no_delight is True
        assert args_legacy.remesh == "triangle"
        assert args_legacy.remesh_vertex_count == 4000
        assert args_legacy.autocast is True
        assert args_legacy.bg_backend == "transparent_background"


class TestDetachedRunnerWiring:
    def test_trellis_sets_env_vars_before_import(self, monkeypatch):
        monkeypatch.delenv("ATTN_BACKEND", raising=False)
        monkeypatch.delenv("SPCONV_ALGO", raising=False)
        fake_mod = MagicMock()
        with (
            patch.dict(sys.modules, {"src.engines.trellis_engine": fake_mod}),
            patch("src.runners.run_trellis.run_detached_engine") as mock_run,
        ):
            run_trellis.main(["--bake-uv-texture"])
        assert os.environ["ATTN_BACKEND"] == "xformers"
        assert os.environ["SPCONV_ALGO"] == "native"
        fake_mod.TrellisEngine.assert_called_once()
        kwargs = fake_mod.TrellisEngine.call_args.kwargs
        assert kwargs["slat_steps"] == 12
        assert kwargs["sparse_steps"] == 12
        assert kwargs["staged_offload"] is True
        assert kwargs["bake_uv_texture"] is True
        mock_run.assert_called_once()

    def test_lgm_defaults_elevation_to_input_elevation(self):
        fake_mod = MagicMock()
        with (
            patch.dict(sys.modules, {"src.engines.lgm_engine": fake_mod}),
            patch("src.runners.run_lgm.run_detached_engine") as mock_run,
        ):
            run_lgm.main(["--input-elevation", "15.0"])
        kwargs = fake_mod.LGMEngine.call_args.kwargs
        assert kwargs["elevation"] == 15.0
        assert kwargs["mesh_method"] == "proxy_mc"
        mock_run.assert_called_once()

    def test_spar3d_enables_delighting_by_default(self):
        fake_mod = MagicMock()
        with (
            patch.dict(sys.modules, {"src.engines.spar3d_engine": fake_mod}),
            patch("src.runners.run_spar3d.run_detached_engine") as mock_run,
        ):
            run_spar3d.main([])
        kwargs = fake_mod.Spar3dEngine.call_args.kwargs
        assert kwargs["estimate_illumination"] is True
        assert kwargs["remesh"] == "none"
        assert kwargs["use_autocast"] is False
        mock_run.assert_called_once()

        fake_mod.reset_mock()
        with (
            patch.dict(sys.modules, {"src.engines.spar3d_engine": fake_mod}),
            patch("src.runners.run_spar3d.run_detached_engine"),
        ):
            run_spar3d.main(["--legacy-no-delight", "--autocast"])
        assert fake_mod.Spar3dEngine.call_args.kwargs["estimate_illumination"] is False
        assert fake_mod.Spar3dEngine.call_args.kwargs["use_autocast"] is True
