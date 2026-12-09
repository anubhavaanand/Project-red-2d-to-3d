"""Tests for deterministic v2.1 release-reproduction helpers."""

import hashlib
import json

import numpy as np
import pandas as pd

from scripts.bootstrap_cis import bootstrap_cis
from scripts.build_mesh_manifest_v21 import inspect_mesh


def test_inspect_mesh_hashes_bytes_and_counts_topology(tmp_path):
    payload = b"# comment\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
    path = tmp_path / "triangle.obj"
    path.write_bytes(payload)

    measured = inspect_mesh(path)

    assert measured == {
        "file_size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "vertex_count": 3,
        "face_count": 1,
    }


def test_bootstrap_is_deterministic_and_paired():
    rows = []
    for index in range(8):
        for engine, offset in (("TripoSR", 0.0), ("LGM", 0.1), ("SPAR3D", -0.1), ("TRELLIS", -0.2)):
            rows.append(
                {
                    "engine": engine,
                    "sample_id": f"object-{index}",
                    "chamfer_distance": index + offset,
                }
            )
    frame = pd.DataFrame(rows)

    first = bootstrap_cis(frame, ("chamfer_distance",), resamples=200, seed=42)
    second = bootstrap_cis(frame, ("chamfer_distance",), resamples=200, seed=42)

    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    assert first["resamples"] == 200
    assert first["sample_id_count"] == 8
    assert first["ddof"] == 1
    for engine in first["engines"]:
        stats = first["engines"][engine]["chamfer_distance"]
        assert stats["mean"] == frame.loc[frame.engine == engine, "chamfer_distance"].mean()
        assert len(stats["ci95"]) == 2
        assert np.isfinite(stats["ci95"]).all()


def test_constant_metric_has_degenerate_interval():
    frame = pd.DataFrame(
        [
            {"engine": engine, "sample_id": f"object-{index}", "chamfer_distance": 0.5}
            for index in range(4)
            for engine in ("TripoSR", "LGM", "SPAR3D", "TRELLIS")
        ]
    )
    report = bootstrap_cis(frame, ("chamfer_distance",), resamples=20, seed=42)
    for engine in report["engines"].values():
        assert engine["chamfer_distance"]["ci95"] == [0.5, 0.5]
