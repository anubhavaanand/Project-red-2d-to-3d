"""Tests for EVAL-36 (--single-gamma / single_gamma), LGM_ELEVATION hook, and GSO v2.1 manifests."""

from __future__ import annotations

import json
from pathlib import Path

from src.runners import common

REPO = Path(__file__).parent.parent


class TestSingleGammaWiring:
    def test_common_runner_exposes_single_gamma_flag(self):
        import argparse

        parser = argparse.ArgumentParser()
        common.add_common_runner_args(parser, "outputs/test")
        defaults = parser.parse_args([])
        assert defaults.single_gamma is False
        enabled = parser.parse_args(["--single-gamma"])
        assert enabled.single_gamma is True

    def test_benchmark_runner_and_protocol_wire_single_gamma(self):
        src = (REPO / "src" / "evaluation" / "benchmark_runner.py").read_text()
        assert "single_gamma: bool = False" in src
        assert "single_gamma=self.protocol.single_gamma" in src
        assert "elif not single_gamma:" in src


class TestV21ManifestsAndNotebooks:
    def test_v21_replacement_and_ablation_manifests_match_clean_manifest(self):
        v2 = json.loads((REPO / "datasets" / "gso_eval_v2_clean.json").read_text())
        rep = json.loads((REPO / "datasets" / "gso_replacements_v2.json").read_text())
        abl = json.loads((REPO / "datasets" / "gso_lgm_ablation_v2.json").read_text())

        v2_ids = set(v2["object_ids"])
        assert len(v2_ids) == 100
        assert rep["count"] == len(rep["object_ids"]) == 9
        assert set(rep["object_ids"]).issubset(v2_ids)
        assert not (set(v2.get("excluded_from_v2_audit", {})) & v2_ids)
        assert abl["count"] == len(abl["object_ids"]) == 10
        assert set(abl["object_ids"]).issubset(v2_ids)

    def test_lgm_notebook_exposes_elevation_hook_and_isolated_output_dir(self):
        nb = json.loads((REPO / "kaggle" / "lgm_only" / "kernel_lgm_only.ipynb").read_text())
        c4 = "".join(nb["cells"][4]["source"])
        assert 'os.environ.get("LGM_ELEVATION", "15.0")' in c4
        assert 'OUTPUT_DIR.parent / f"lgm_el{elevation}"' in c4
        assert '"--elevation", elevation' in c4

    def test_all_notebooks_include_hf_token_variants(self):
        for nb_path in sorted((REPO / "kaggle").glob("*_only/kernel_*_only.ipynb")):
            nb = json.loads(nb_path.read_text())
            c1 = "".join(nb["cells"][1]["source"])
            assert '"HF_TOKEN"' in c1
            assert '"HF_tOKEN"' in c1
