"""Tests for manifest loader, BenchmarkRunner manifest wiring, and per-engine validation (#392)."""

from __future__ import annotations

import ast
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from src.data.manifests import load_manifest, manifest_object_ids, manifest_regimes

ROOT = Path(__file__).parent.parent
MANIFEST_V2 = ROOT / "datasets" / "gso_eval_v2_clean.json"
SMOKE_V2 = ROOT / "datasets" / "gso_smoke_v2.json"
RUNNER_PATH = ROOT / "src" / "evaluation" / "benchmark_runner.py"
VALIDATOR_PATH = ROOT / "scripts" / "validate_results.py"


def _load_validator():
    spec = importlib.util.spec_from_file_location("validate_results", VALIDATOR_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["validate_results"] = mod
    spec.loader.exec_module(mod)
    return mod


def _rows(engine: str, count: int) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "engine": engine,
                "sample_id": f"obj_{i}",
                "latency_s": 1.0,
                "vram_peak_gb": 2.0,
                "chamfer_distance": 0.1,
                "f_score_0.1": 0.85,
                "f_score_0.2": 0.95,
                "f_score_0.5": 1.0,
                "psnr": 20.0,
                "lpips": 0.15,
            }
            for i in range(count)
        ]
    )


class TestManifestHelpers:
    def test_v2_manifests_load_ids_and_regimes(self):
        ids = manifest_object_ids(MANIFEST_V2)
        regimes = manifest_regimes(MANIFEST_V2)
        assert len(ids) == 100
        assert set(ids) == set(regimes)
        assert regimes["Down_To_Earth_Orchid_Pot_Ceramic_Red"] == "stress_concave_thin"

        smoke_ids = manifest_object_ids(SMOKE_V2)
        smoke_regimes = manifest_regimes(SMOKE_V2)
        assert len(smoke_ids) == 6
        assert smoke_regimes["Threshold_Porcelain_Teapot_White"] == "stress_white_albedo"

    def test_count_mismatch_raises(self, tmp_path):
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps({"count": 3, "object_ids": ["A"]}), encoding="utf-8")
        with pytest.raises(RuntimeError, match="declares count=3"):
            load_manifest(bad)


class TestRunnerManifestWiring:
    def test_runner_accepts_and_forwards_manifest_path(self):
        src = RUNNER_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src)
        cls = next(
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "BenchmarkRunner"
        )
        init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
        arg_names = [a.arg for a in init.args.args]
        assert "manifest_path" in arg_names
        assert "manifest_path=self.manifest_path" in src
        assert 'getattr(sample, "regime", None)' in src
        assert 'row["regime"] = _regime' in src

    def test_load_gso_samples_attaches_regime(self, tmp_path):
        pytest.importorskip("torch")
        from src.evaluation.benchmark_runner import load_gso_samples

        root = tmp_path / "gso"
        for oid in ("Dino_3", "Toaster"):
            d = root / oid
            (d / "images").mkdir(parents=True)
            (d / "meshes").mkdir()
            (d / "meshes" / "m.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
            (d / "images" / "000.png").write_bytes(b"\x89PNG\r\n\x1a\n")

        man = tmp_path / "man.json"
        man.write_text(
            json.dumps(
                {
                    "version": "2.0",
                    "count": 2,
                    "object_ids": ["Dino_3", "Toaster"],
                    "regimes": {"Dino_3": "core_clean", "Toaster": "stress_specular_metallic"},
                }
            )
        )
        samples = load_gso_samples(root, num_samples=2, manifest_path=man)
        assert {s.sample_id: s.regime for s in samples} == {
            "Dino_3": "core_clean",
            "Toaster": "stress_specular_metallic",
        }


class TestPerEngineAndSmokeValidation:
    def test_single_engine_100_rows_validates(self):
        vr = _load_validator()
        df = _rows("LGM", 100)
        assert vr.validate(df, engines={"LGM"}, expected_per_engine=100) == []
        assert len(vr.validate(df, engines={"LGM"}, expected_per_engine=6)) >= 1

    def test_cli_validates_json_with_engine_and_smoke_manifest(self, tmp_path):
        out = tmp_path / "triposr_results.json"
        out.write_text(_rows("TripoSR", 6).to_json(orient="records"), encoding="utf-8")
        proc = subprocess.run(
            [
                sys.executable,
                str(VALIDATOR_PATH),
                str(out),
                "--engine",
                "TripoSR",
                "--manifest",
                str(SMOKE_V2),
            ],
            capture_output=True,
            text=True,
            cwd=str(ROOT),
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert "PASS:" in proc.stdout


class TestFuelIngestFallback:
    def test_download_fuel_zip_and_extract(self, tmp_path, monkeypatch):
        import io
        import urllib.request
        import zipfile

        from src.data.gso_ingest import _download_fuel_zip, _extract_mesh_archive

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("meshes/model.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
            zf.writestr("materials/textures/texture.png", b"\x89PNG\r\n\x1a\n")
        raw_zip = buf.getvalue()

        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return raw_zip

        seen = {}

        def _fake_urlopen(req, timeout=60):
            seen["url"] = req.full_url
            return _FakeResp()

        monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
        zip_path = _download_fuel_zip("Dino_3", tmp_path)
        assert (
            seen["url"]
            == "https://fuel.gazebosim.org/1.0/GoogleResearch/models/Dino_3/1/Dino_3.zip"
        )

        ds_root = tmp_path / "gso"
        _extract_mesh_archive(zip_path, "Dino_3.zip", "Dino_3", ds_root)
        assert (ds_root / "Dino_3" / "meshes" / "model.obj").is_file()
        assert (ds_root / "Dino_3" / "meshes" / "texture.png").is_file()

    def test_download_fuel_zip_falls_back_to_openrobotics_and_skips_collision_obj(
        self, tmp_path, monkeypatch
    ):
        import io
        import urllib.error
        import urllib.request
        import zipfile

        from src.data.gso_ingest import _download_fuel_zip, _extract_mesh_archive

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("meshes/LampAndStand_Col.obj", "v 0 0 0\n")
            zf.writestr("meshes/LampAndStand.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
            zf.writestr("meshes/LampAndStand_Diffuse.png", b"\x89PNG\r\n\x1a\n")
        raw_zip = buf.getvalue()

        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return raw_zip

        seen_urls = []

        def _fake_urlopen(req, timeout=60):
            seen_urls.append(req.full_url)
            if "/GoogleResearch/" in req.full_url:
                raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)
            return _FakeResp()

        monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
        zip_path = _download_fuel_zip("LampAndStand", tmp_path)
        assert seen_urls == [
            "https://fuel.gazebosim.org/1.0/GoogleResearch/models/LampAndStand/1/LampAndStand.zip",
            "https://fuel.gazebosim.org/1.0/OpenRobotics/models/LampAndStand/1/LampAndStand.zip",
        ]

        ds_root = tmp_path / "gso"
        _extract_mesh_archive(zip_path, "LampAndStand.zip", "LampAndStand", ds_root)
        assert (ds_root / "LampAndStand" / "meshes" / "LampAndStand.obj").is_file()
        assert not (ds_root / "LampAndStand" / "meshes" / "LampAndStand_Col.obj").exists()
