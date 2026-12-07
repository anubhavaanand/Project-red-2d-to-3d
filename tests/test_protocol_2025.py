"""Stage 2 Protocol-Locked CI Contract Tests for 2025 3D Benchmark Expansion."""

from __future__ import annotations

import json
import re
from pathlib import Path

from src.evaluation.protocol_2025 import (
    ENGINE_REGISTRY_2025,
    LOCKED_STAGE2_PROTOCOL,
    validate_2025_run_row,
)

REPO = Path(__file__).parent.parent


class TestStage2PilotManifest:
    def test_pilot_manifest_is_strict_stratified_v21_subset(self):
        v21 = json.loads((REPO / "datasets" / "gso_eval_v2_clean.json").read_text())
        pilot = json.loads((REPO / "datasets" / "gso_2025_pilot_10.json").read_text())

        assert pilot["version"] == "2.1-2025-pilot"
        assert pilot["count"] == len(pilot["object_ids"]) == 10
        assert len(set(pilot["object_ids"])) == 10

        v21_regimes = v21["regimes"]
        excluded = set(v21.get("excluded_from_v2_audit", {}))
        for sid in pilot["object_ids"]:
            assert sid in v21_regimes, f"{sid} missing from GSO v2.1"
            assert sid not in excluded, f"{sid} is excluded in v2.1 audit"
            assert pilot["regimes"][sid] == v21_regimes[sid]

        counts = {}
        for r in pilot["regimes"].values():
            counts[r] = counts.get(r, 0) + 1
        assert counts == {
            "core_clean": 4,
            "stress_concave_thin": 2,
            "stress_specular_metallic": 2,
            "stress_white_albedo": 2,
        }


class TestLockedProtocolAndRegistry:
    def test_locked_protocol_matches_paper1_invariants(self):
        p = LOCKED_STAGE2_PROTOCOL
        assert p.num_surface_points == 10000
        assert p.icp_iterations == 5
        assert p.alignment_yaw_steps == 12
        assert p.visual_yaw_steps == 24
        assert p.upright_cos_threshold == 0.82
        assert p.color_penalty_weight == 0.12
        assert p.use_vis_transform_for_metrics is False
        assert p.single_gamma_for_qualitative is True
        assert p.t4_usable_vram_gib == 14.56

    def test_engine_registry_2025_specs_and_turing_fallbacks(self):
        expected = {
            "TRELLIS",
            "SPAR3D",
            "InstantMesh",
            "Hunyuan3D-2.0",
            "Hunyuan3D-2.1",
            "TripoSG",
            "Hunyuan3D-2.0-Shape",
            "Direct3D-S2",
            "Sparc3D",
            "LATTICE",
        }
        assert expected.issubset(set(ENGINE_REGISTRY_2025))
        for eid, spec in ENGINE_REGISTRY_2025.items():
            assert spec.engine_id == eid
            assert re.match(r"^\d{4}\.\d{5}$", spec.arxiv_id)
            assert spec.repo_url.startswith("https://")
            if spec.requires_flash_attn_sm80:
                assert spec.turing_fallback_backend in {"sdpa", "xformers"}

    def test_validate_2025_run_row_enforces_track_and_vram_contracts(self):
        ok_geom = {
            "engine": "TripoSG",
            "track": "geometry_only",
            "vram_peak_gb": 10.4,
            "chamfer_distance": 0.068,
            "f_score_0.1": 0.945,
            "f_score_0.2": 0.992,
            "psnr": None,
            "lpips": None,
            "ssim": None,
        }
        assert validate_2025_run_row(ok_geom) == []

        bad_geom_fake_psnr = dict(ok_geom, psnr=21.0)
        assert validate_2025_run_row(bad_geom_fake_psnr)

        bad_geom_oom = dict(ok_geom, vram_peak_gb=15.1)
        assert validate_2025_run_row(bad_geom_oom)

        ok_tex = {
            "engine": "InstantMesh",
            "track": "textured",
            "vram_peak_gb": 9.8,
            "chamfer_distance": 0.105,
            "f_score_0.1": 0.860,
            "f_score_0.2": 0.975,
            "psnr": 19.4,
            "lpips": 0.205,
            "ssim": 0.790,
        }
        assert validate_2025_run_row(ok_tex) == []

        bad_tex_missing_lpips = dict(ok_tex, lpips=None)
        assert validate_2025_run_row(bad_tex_missing_lpips)
