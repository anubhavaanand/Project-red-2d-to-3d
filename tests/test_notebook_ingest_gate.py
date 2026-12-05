"""Tests that detached Kaggle kernels and shared runner pipeline fail loudly on missing/incomplete data (NB-06 / NB-10)."""

import ast
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
KERNELS = {
    "triposr_only": ROOT / "kaggle" / "triposr_only" / "kernel_triposr_only.ipynb",
    "lgm_only": ROOT / "kaggle" / "lgm_only" / "kernel_lgm_only.ipynb",
    "trellis_only": ROOT / "kaggle" / "trellis_only" / "kernel_trellis_only.ipynb",
    "spar3d_only": ROOT / "kaggle" / "spar3d_only" / "kernel_spar3d_only.ipynb",
}
INGEST = ROOT / "src" / "data" / "gso_ingest.py"
COMMON_RUNNER = ROOT / "src" / "runners" / "common.py"


def _cell_sources(path: Path) -> dict[int, str]:
    nb = json.loads(path.read_text())
    return {i: "".join(c["source"]) for i, c in enumerate(nb["cells"])}


class TestDetachedNotebooksAreValid:
    def test_only_detached_kernels_exist(self):
        kaggle_dirs = sorted(p.name for p in (ROOT / "kaggle").iterdir() if p.is_dir())
        assert kaggle_dirs == ["lgm_only", "spar3d_only", "trellis_only", "triposr_only"]

    @pytest.mark.parametrize("name,path", sorted(KERNELS.items()))
    def test_notebook_is_valid_json_and_python(self, name, path):
        nb = json.loads(path.read_text())
        assert "cells" in nb and nb.get("nbformat") == 4
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]))

    @pytest.mark.parametrize("name,path", sorted(KERNELS.items()))
    def test_runner_invocation_uses_check_true_and_manifest(self, name, path):
        run_cell = _cell_sources(path)[4]
        assert "subprocess.run(cmd, cwd=CODE_DIR, env=env, check=True)" in run_cell
        assert '"--manifest"' in run_cell
        assert "MANIFEST_PATH" in run_cell


class TestIngestAndValidationGates:
    """NB-06 / NB-10: ingest and detached runner validation must fail loudly."""

    def test_ingest_raises_on_missing_or_unrendered_assets(self):
        src = INGEST.read_text()
        assert "raise RuntimeError" in src
        assert "GSO zips missing upstream" in src
        assert "Failed rendering views for" in src

    def test_common_runner_runs_validate_results_and_raises_on_failure(self):
        src = COMMON_RUNNER.read_text()
        assert "validate_results.py" in src
        assert '"--manifest"' in src
        assert "Results validation failed" in src
        assert "raise RuntimeError" in src
