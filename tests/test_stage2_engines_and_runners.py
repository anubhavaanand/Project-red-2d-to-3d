"""Unit & contract tests for Stage-2 2025 engines, runners, geometry_only validation, and Kaggle pilots."""

from __future__ import annotations

import ast
import importlib
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
from PIL import Image

REPO = Path(__file__).parent.parent


def _torch_stub() -> ModuleType:
    """Minimal torch stub so torch-importing modules load cleanly in CPU-only CI."""
    mod = ModuleType("torch")
    mod.no_grad = lambda: lambda fn: fn
    mod.device = lambda s="cpu": SimpleNamespace(type="cpu" if "cpu" in str(s) else "cuda")
    mod.float16 = "float16"
    mod.float32 = "float32"
    mod.cuda = SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)
    return mod


class TestStage2EngineExportsAndAST:
    def test_lazy_exports_in_engines_init(self):
        init_src = (REPO / "src" / "engines" / "__init__.py").read_text()
        for name in ("TripoSGEngine", "Hunyuan3D2Engine", "InstantMeshEngine"):
            assert f'"{name}"' in init_src

    def test_stage2_engines_and_runners_ast_contracts(self):
        engine_files = [
            REPO / "src" / "engines" / "triposg_engine.py",
            REPO / "src" / "engines" / "hunyuan3d2_engine.py",
            REPO / "src" / "engines" / "instantmesh_engine.py",
        ]
        for path in engine_files:
            src = path.read_text()
            assert "sys.path.insert" not in src, f"Forbidden sys.path.insert in {path.name}"
            tree = ast.parse(src)

            # Top-level must not import huggingface_hub or upstream pipelines
            for node in tree.body:
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    mod_name = getattr(node, "module", None) or ""
                    names = [a.name for a in node.names]
                    assert "huggingface_hub" not in mod_name and "huggingface_hub" not in names

            methods = {
                n.name: n
                for cls in ast.walk(tree)
                if isinstance(cls, ast.ClassDef)
                for n in cls.body
                if isinstance(n, ast.FunctionDef)
            }
            assert "load_model" in methods
            assert [a.arg for a in methods["load_model"].args.args] == ["self"]
            assert "unload_model" in methods
            unload_src = ast.unparse(methods["unload_model"])
            assert "free_cuda_cache()" in unload_src
            assert "super().unload_model()" in unload_src


class TestOutputHelpersAndExtractors:
    def test_prepare_rgba_and_white_rgb(self):
        from src.engines._outputs import prepare_rgba_and_white_rgb

        img = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
        img.putpixel((4, 4), (200, 100, 50, 255))
        rgba, rgb = prepare_rgba_and_white_rgb(img)
        assert rgba.mode == "RGBA" and rgb.mode == "RGB"
        assert rgb.getpixel((0, 0)) == (255, 255, 255)
        assert rgb.getpixel((4, 4)) == (200, 100, 50)

    def test_mesh3d_from_trimesh_strips_and_normalizes_appearance(self):
        from src.engines._outputs import mesh3d_from_trimesh

        dummy = SimpleNamespace(
            vertices=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
            faces=np.array([[0, 1, 2]], dtype=np.int64),
            visual=SimpleNamespace(
                vertex_colors=np.array([[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]])
            ),
        )
        geom_only = mesh3d_from_trimesh(dummy, engine="TripoSG", include_appearance=False)
        assert geom_only.vertex_colors is None
        assert geom_only.uv_coords is None
        assert geom_only.texture_map is None

        textured = mesh3d_from_trimesh(dummy, engine="Hunyuan3D-2.0", include_appearance=True)
        assert textured.vertex_colors is not None
        assert textured.vertex_colors.shape == (3, 3)
        assert np.allclose(textured.vertex_colors.max(), 1.0)

        # Unwrap (verts, faces) raw tuple cleanly when emitted inside a list
        from_pair = mesh3d_from_trimesh(
            [(dummy.vertices, dummy.faces)], engine="TripoSG", include_appearance=False
        )
        assert from_pair.vertices.shape == (3, 3) and from_pair.faces.shape == (1, 3)

    def test_triposg_predict_prefers_meshes_over_samples_tuple_list(self):
        verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.int64)
        trimesh_like = SimpleNamespace(vertices=verts, faces=faces, visual=None)
        fake_pipe_out = SimpleNamespace(samples=[(verts, faces)], meshes=[trimesh_like])
        torch_stub = _torch_stub()
        torch_stub.Generator = lambda device=None: SimpleNamespace(manual_seed=lambda s: s)
        with patch.dict(sys.modules, {"torch": torch_stub}):
            mod = importlib.import_module("src.engines.triposg_engine")
            eng = mod.TripoSGEngine(device="cpu")
            eng._pipe = lambda **kw: fake_pipe_out
            res = eng.predict(Image.new("RGBA", (8, 8), (255, 255, 255, 255)))
            assert res.mesh.vertices.shape == (3, 3)
            assert res.mesh.vertex_colors is None

    def test_extract_instantmesh_payload_tuple_and_mesh(self):
        with patch.dict(sys.modules, {"torch": _torch_stub()}):
            mod = importlib.import_module("src.engines.instantmesh_engine")
            verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
            faces = np.array([[0, 1, 2]], dtype=np.int64)
            cols = np.array([[255, 128, 0], [0, 255, 0], [0, 0, 255]], dtype=np.uint8)
            mesh = mod._extract_instantmesh_payload((verts, faces, cols))
            assert mesh.vertex_colors is not None
            assert mesh.vertex_colors.dtype == np.float32
            assert float(mesh.vertex_colors.max()) <= 1.0


class TestStage2RunnersAndValidation:
    def test_runner_parsers_default_to_stage2_pilot_manifest(self):
        from src.runners import run_hunyuan3d2, run_instantmesh, run_triposg

        t_args = run_triposg.build_parser().parse_args([])
        assert Path(t_args.manifest).name == "gso_2025_pilot_10.json"
        assert str(t_args.output_dir).endswith("outputs/triposg_only")
        assert t_args.num_inference_steps == 50

        h_args = run_hunyuan3d2.build_parser().parse_args([])
        assert Path(h_args.manifest).name == "gso_2025_pilot_10.json"
        assert h_args.with_texture is False
        assert h_args.staged_offload is True
        h_tex = run_hunyuan3d2.build_parser().parse_args(["--with-texture", "--no-staged-offload"])
        assert h_tex.with_texture is True
        assert h_tex.staged_offload is False

        i_args = run_instantmesh.build_parser().parse_args([])
        assert Path(i_args.manifest).name == "gso_2025_pilot_10.json"
        assert i_args.diffusion_steps == 75
        assert i_args.staged_offload is True

    def test_runner_mains_instantiate_canonical_engines(self):
        from src.runners import run_hunyuan3d2, run_instantmesh, run_triposg

        with patch.dict(sys.modules, {"torch": _torch_stub()}):
            with patch("src.runners.run_triposg.run_detached_engine") as mock_run:
                run_triposg.main([])
                eng, name, _args = mock_run.call_args.args
                assert name == "TripoSG"
                assert eng.get_engine_info()["track"] == "geometry_only"

            with patch("src.runners.run_hunyuan3d2.run_detached_engine") as mock_run:
                run_hunyuan3d2.main([])
                eng, name, _args = mock_run.call_args.args
                assert name == "Hunyuan3D-2.0-Shape"
                assert eng.get_engine_info()["track"] == "geometry_only"

            with patch("src.runners.run_hunyuan3d2.run_detached_engine") as mock_run:
                run_hunyuan3d2.main(["--with-texture"])
                eng, name, _args = mock_run.call_args.args
                assert name == "Hunyuan3D-2.0"
                assert eng.get_engine_info()["track"] == "textured"

            with patch("src.runners.run_instantmesh.run_detached_engine") as mock_run:
                run_instantmesh.main([])
                eng, name, _args = mock_run.call_args.args
                assert name == "InstantMesh"
                assert eng.get_engine_info()["track"] == "textured"

    def test_validate_results_geometry_only_contract(self, tmp_path: Path):
        from scripts.validate_results import main as validate_main
        from scripts.validate_results import validate

        ok_df = pd.DataFrame(
            [
                {
                    "engine": "TripoSG",
                    "sample_id": "obj_1",
                    "chamfer_distance": 0.06,
                    "f_score_0.1": 0.94,
                    "f_score_0.2": 0.99,
                    "f_score_0.5": 0.999,
                    "psnr": np.nan,
                    "lpips": np.nan,
                    "ssim": np.nan,
                    "latency_s": 5.0,
                    "vram_peak_gb": 9.8,
                }
            ]
        )
        assert validate(ok_df, engines={"TripoSG"}, expected_per_engine=1, geometry_only=True) == []

        manifest = tmp_path / "m.json"
        manifest.write_text(json.dumps({"object_ids": ["obj_1"]}))
        csv_path = tmp_path / "results.csv"
        ok_df.to_csv(csv_path, index=False)
        assert (
            validate_main(
                [
                    str(csv_path),
                    "--engine",
                    "TripoSG",
                    "--manifest",
                    str(manifest),
                    "--geometry-only",
                ]
            )
            == 0
        )

        # Non-NaN PSNR must fail under --geometry-only
        bad_df = ok_df.copy()
        bad_df["psnr"] = 18.0
        errs = validate(bad_df, engines={"TripoSG"}, expected_per_engine=1, geometry_only=True)
        assert any("non-NaN psnr" in e for e in errs)

    def test_common_runner_auto_enables_geometry_only_flag(self, tmp_path: Path):
        from src.runners import common, run_triposg

        manifest = tmp_path / "m.json"
        manifest.write_text(json.dumps({"object_ids": ["a"]}))
        out_dir = tmp_path / "out"
        args = run_triposg.build_parser().parse_args(
            [
                "--manifest",
                str(manifest),
                "--dataset-dir",
                str(tmp_path),
                "--output-dir",
                str(out_dir),
                "--skip-ingest",
            ]
        )
        fake_engine = SimpleNamespace(get_engine_info=lambda: {"track": "geometry_only"})
        fake_runner_cls = MagicMock()
        fake_runner_cls.return_value.run.return_value = pd.DataFrame([{"object_id": "a"}])
        fake_proto_cls = MagicMock()
        fake_br_mod = SimpleNamespace(
            BenchmarkRunner=fake_runner_cls, ProtocolConfig=fake_proto_cls
        )
        fake_ds_mod = SimpleNamespace(GSODataset=MagicMock(), load_manifest=lambda p: ["a"])

        with (
            patch.dict(
                sys.modules,
                {
                    "src.evaluation.benchmark_runner": fake_br_mod,
                    "src.data.gso_loader": fake_ds_mod,
                },
            ),
            patch("src.runners.common.subprocess.run") as mock_sub,
        ):
            mock_sub.return_value = SimpleNamespace(returncode=0, stdout="OK", stderr="")
            common.run_detached_engine(fake_engine, "TripoSG", args)
            assert fake_proto_cls.call_args.kwargs["geometry_only"] is True
            val_cmd = mock_sub.call_args.args[0]
            assert "--geometry-only" in val_cmd


class TestKaggle2025PilotNotebooks:
    def test_kaggle_2025_notebooks_valid_and_protocol_pinned(self):
        expected = {
            "triposg_only": ("kernel_triposg_only.ipynb", "src.runners.run_triposg"),
            "hunyuan3d2_only": ("kernel_hunyuan3d2_only.ipynb", "src.runners.run_hunyuan3d2"),
            "instantmesh_only": ("kernel_instantmesh_only.ipynb", "src.runners.run_instantmesh"),
        }
        for folder, (nb_name, runner_mod) in expected.items():
            d = REPO / "kaggle_2025" / folder
            meta = json.loads((d / "kernel-metadata.json").read_text())
            assert meta["code_file"] == nb_name
            assert meta["enable_gpu"] is True
            nb = json.loads((d / nb_name).read_text())
            assert nb["nbformat"] == 4
            code_srcs = []
            for cell in nb["cells"]:
                if cell["cell_type"] == "code":
                    src = "".join(cell["source"])
                    ast.parse(src)
                    code_srcs.append(src)
            full_code = "\n".join(code_srcs)
            assert "https://github.com/anubhavaanand/Project-red-2d-to-3d.git" in full_code
            assert "datasets/gso_2025_pilot_10.json" in full_code
            assert runner_mod in full_code
            assert "HF_TOKEN" in full_code and "HF_tOKEN" in full_code
