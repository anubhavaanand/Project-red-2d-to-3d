"""Shared 4x1 detached vs legacy 2x2 run directory resolution for analysis scripts."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

ENGINE_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("triposr", "TripoSR", "#1f77b4", "batch1_100obj_v35"),
    ("lgm", "LGM", "#ff7f0e", "batch1_100obj_v35"),
    ("trellis", "TRELLIS", "#2ca02c", "batch2_100obj_v35"),
    ("spar3d", "SPAR3D", "#9467bd", "batch2_100obj_v35"),
)


def resolve_batch_engines(
    kaggle_runs: Path, *, include_colors: bool = False
) -> dict[str, list[tuple[str, ...]]]:
    """Return ``{batch_dir: [(engine_dir, display_name[, color_hex]), ...]}``.

    Prefers the 4x1 detached layout (``<slug>_only/outputs/<slug>_only``) whenever
    present on disk, falling back per engine to the legacy 2x2 layout
    (``batch1_100obj_v35`` / ``batch2_100obj_v35``).
    """
    resolved: dict[str, list[tuple[str, ...]]] = OrderedDict()
    for slug, display_name, color_hex, legacy_batch in ENGINE_SPECS:
        detached_batch = f"{slug}_only"
        detached_dir = kaggle_runs / detached_batch / "outputs" / detached_batch
        if detached_dir.exists():
            batch_dir = detached_batch
            engine_dir = detached_batch
        else:
            batch_dir = legacy_batch
            engine_dir = slug
        entry: tuple[str, ...] = (
            (engine_dir, display_name, color_hex) if include_colors else (engine_dir, display_name)
        )
        resolved.setdefault(batch_dir, []).append(entry)
    return dict(resolved)
