#!/usr/bin/env python3
"""Build and verify the complete v2.1 mesh provenance manifest.

The result CSV is the row/object contract. Raw OBJ files stay outside the git
repository; this manifest records their relative paths, sizes, topology counts,
and SHA-256 digests without copying them into the release.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ENGINE_DIRS = {"TripoSR": "triposr", "LGM": "lgm", "SPAR3D": "spar3d", "TRELLIS": "trellis"}
FIELDS = [
    "engine",
    "sample_id",
    "run_root",
    "protocol_version",
    "path",
    "file_size_bytes",
    "file_size_mb",
    "sha256",
    "vertex_count",
    "face_count",
]


def mesh_path(run_root: Path, engine: str, sample_id: str) -> Path:
    folder = ENGINE_DIRS[engine]
    return (
        run_root
        / f"{folder}_only"
        / "outputs"
        / f"{folder}_only"
        / "qualitative"
        / sample_id
        / f"{engine}_mesh.obj"
    )


def inspect_mesh(path: Path) -> dict[str, int | str]:
    """Hash one OBJ and count its vertices/faces in a single streaming pass."""
    digest = hashlib.sha256()
    vertices = 0
    faces = 0
    size = 0
    with path.open("rb") as handle:
        for line in handle:
            digest.update(line)
            size += len(line)
            if line.startswith(b"v "):
                vertices += 1
            elif line.startswith(b"f "):
                faces += 1
    return {
        "file_size_bytes": size,
        "sha256": digest.hexdigest(),
        "vertex_count": vertices,
        "face_count": faces,
    }


def build_manifest(results: Path, run_root: Path, require_complete: bool = True) -> list[dict]:
    with results.open(newline="", encoding="utf-8") as handle:
        result_rows = list(csv.DictReader(handle))
    if require_complete and (
        len(result_rows) != 400
        or any(sum(row["engine"] == engine for row in result_rows) != 100 for engine in ENGINE_DIRS)
    ):
        raise ValueError("v2.1 requires exactly 100 result rows for each of the four engines")

    manifest = []
    for result in result_rows:
        engine = result["engine"]
        sample_id = result["sample_id"]
        path = mesh_path(run_root, engine, sample_id)
        if not path.is_file():
            raise FileNotFoundError(f"missing mesh: {path}")
        measured = inspect_mesh(path)
        for field in ("vertex_count", "face_count"):
            if measured[field] != int(result[field]):
                raise ValueError(
                    f"{engine}/{sample_id}: {field}={measured[field]} in OBJ, "
                    f"but {result[field]} in result CSV"
                )
        mesh_mb = measured["file_size_bytes"] / 1_000_000
        if abs(mesh_mb - float(result["mesh_size_mb"])) > 0.000500001:
            raise ValueError(f"{engine}/{sample_id}: mesh_size_mb disagrees with OBJ bytes")
        manifest.append(
            {
                "engine": engine,
                "sample_id": sample_id,
                "run_root": run_root.name,
                "protocol_version": "v2.1",
                "path": path.relative_to(run_root).as_posix(),
                **measured,
                "file_size_mb": f"{mesh_mb:.6f}",
            }
        )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True, help="directory containing *_only")
    parser.add_argument(
        "--results", type=Path, default=REPO / "results/unified_results_4engines_100obj.csv"
    )
    parser.add_argument("--output", type=Path, default=REPO / "results/mesh_manifest_v21.csv")
    parser.add_argument(
        "--check-only", action="store_true", help="verify without writing the manifest"
    )
    args = parser.parse_args()

    rows = build_manifest(args.results, args.run_root.resolve())
    if not args.check_only:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    print(
        f"verified {len(rows)} meshes; manifest {'not written' if args.check_only else args.output}"
    )


if __name__ == "__main__":
    main()
