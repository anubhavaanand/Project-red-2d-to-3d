"""Manifest loading and validation helpers for GSO evaluation sets (DATA-15).

Supports both v1 manifests (``datasets/gso_eval_v1.json``) and stratified v2
manifests (``datasets/gso_eval_v2_clean.json``, ``datasets/gso_smoke_v2.json``)
without importing heavy runtime dependencies such as torch.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """Read and validate a GSO dataset manifest JSON file."""
    path = Path(manifest_path)
    if not path.is_file():
        raise RuntimeError(f"[GSO Loader] manifest not found: {path}")

    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"[GSO Loader] cannot read manifest {path}: {exc}") from exc

    if not isinstance(manifest, dict):
        raise RuntimeError(f"[GSO Loader] manifest {path} must be a JSON object")

    ids = manifest.get("object_ids")
    if not isinstance(ids, list) or not ids:
        raise RuntimeError(f"[GSO Loader] manifest {path} has no object_ids list")

    declared = manifest.get("count")
    if isinstance(declared, int) and declared != len(ids):
        raise RuntimeError(
            f"[GSO Loader] manifest {path} declares count={declared} "
            f"but lists {len(ids)} object_ids"
        )

    return manifest


def manifest_object_ids(manifest_path: str | Path) -> list[str]:
    """Return validated object IDs from ``manifest_path`` in manifest order."""
    return list(load_manifest(manifest_path)["object_ids"])


def manifest_regimes(manifest_path: str | Path) -> dict[str, str]:
    """Return mapping ``{object_id: regime_label}`` when present in manifest."""
    manifest = load_manifest(manifest_path)
    raw = manifest.get("regimes")
    if not isinstance(raw, dict):
        return {}
    return {str(k): str(v) for k, v in raw.items()}
