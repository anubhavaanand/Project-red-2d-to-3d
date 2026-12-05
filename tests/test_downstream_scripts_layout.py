"""Tests for 4x1 detached vs legacy 2x2 downstream script path resolution."""

import importlib.util
import sys
from pathlib import Path

LAYOUT = Path(__file__).parent.parent / "scripts" / "_batch_layout.py"


def _load():
    spec = importlib.util.spec_from_file_location("_batch_layout", LAYOUT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_batch_layout"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_falls_back_to_legacy_2x2_when_detached_absent(tmp_path):
    mod = _load()
    mapping = mod.resolve_batch_engines(tmp_path)
    assert mapping == {
        "batch1_100obj_v35": [("triposr", "TripoSR"), ("lgm", "LGM")],
        "batch2_100obj_v35": [("trellis", "TRELLIS"), ("spar3d", "SPAR3D")],
    }


def test_prefers_detached_4x1_layout_when_present(tmp_path):
    mod = _load()
    for slug in ("triposr", "lgm", "trellis", "spar3d"):
        (tmp_path / f"{slug}_only" / "outputs" / f"{slug}_only").mkdir(parents=True)
    mapping = mod.resolve_batch_engines(tmp_path, include_colors=True)
    assert set(mapping.keys()) == {"triposr_only", "lgm_only", "trellis_only", "spar3d_only"}
    assert mapping["trellis_only"] == [("trellis_only", "TRELLIS", "#2ca02c")]
