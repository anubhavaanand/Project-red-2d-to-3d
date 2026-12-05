"""Tests for EXP-03: export_glb creating missing parent directories."""

import numpy as np

from src.engines.base import Mesh3D
from src.export.glb_exporter import export_glb


def test_export_creates_missing_parent_dirs(tmp_path):
    mesh = Mesh3D(
        vertices=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
        faces=np.array([[0, 1, 2]], dtype=np.int64),
    )
    out = tmp_path / "nested" / "deep" / "dir" / "mesh.glb"
    assert not out.parent.exists()
    export_glb(mesh, str(out))
    assert out.exists()
    assert out.stat().st_size > 0
