"""Shared GSO dataset download and view-rendering helper (NB-09 / DATA-15).

Replaces duplicated notebook ingest cells so every detached engine runner and
Kaggle bootstrap notebook drives dataset preparation from a versioned JSON
manifest and explicit camera angles.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import zipfile
from pathlib import Path

from PIL import Image

from .manifests import manifest_object_ids

DEFAULT_GSO_REPO = "suvadityamuk/google-scanned-objects-raw"


def _has_mesh_dir(obj_dir: Path) -> bool:
    meshes = obj_dir / "meshes"
    if not meshes.is_dir():
        return False
    return bool(list(meshes.glob("*.obj")) or list(meshes.glob("*.ply")))


def ensure_gso_assets(
    dataset_dir: str | Path,
    manifest_path: str | Path,
    *,
    num_samples: int | None = None,
    repo_id: str = DEFAULT_GSO_REPO,
    revision: str | None = None,
    input_azimuth_deg: float = 20.0,
    input_elevation_deg: float = 15.0,
    eval_azimuth_deg: float = 65.0,
    eval_elevation_deg: float = 15.0,
    input_resolution: int = 1024,
    eval_resolution: int = 256,
) -> list[str]:
    """Download missing manifest objects from HuggingFace and render canonical views.

    Returns the validated list of prepared object IDs.
    """
    target_ids = manifest_object_ids(manifest_path)
    if num_samples is not None:
        target_ids = target_ids[:num_samples]

    root = Path(dataset_dir)
    root.mkdir(parents=True, exist_ok=True)

    missing = [obj_id for obj_id in target_ids if not _has_mesh_dir(root / obj_id)]
    if missing:
        from huggingface_hub import HfApi, hf_hub_download

        token = os.environ.get("HF_TOKEN")
        api = HfApi(token=token)
        dataset_rev = (
            revision or getattr(api.dataset_info(repo_id, token=token), "sha", None) or "main"
        )
        available_zips = {
            f
            for f in api.list_repo_files(repo_id, repo_type="dataset", revision=dataset_rev)
            if f.endswith(".zip")
        }
        absent_remote = [obj_id for obj_id in missing if f"{obj_id}.zip" not in available_zips]
        if absent_remote:
            raise RuntimeError(f"GSO zips missing upstream in {repo_id}: {absent_remote}")

        with tempfile.TemporaryDirectory(prefix="gso_zips_") as zip_cache:
            for idx, obj_id in enumerate(missing, start=1):
                zname = f"{obj_id}.zip"
                last_err: Exception | None = None
                zp: str | None = None
                for attempt in range(1, 5):
                    try:
                        zp = hf_hub_download(
                            repo_id,
                            zname,
                            repo_type="dataset",
                            revision=dataset_rev,
                            local_dir=zip_cache,
                            token=token,
                        )
                        break
                    except Exception as exc:
                        last_err = exc
                        print(f"[GSO Ingest] retry {attempt}/4 for {zname}: {exc}")
                if zp is None:
                    raise RuntimeError(f"Failed downloading {zname}") from last_err

                with tempfile.TemporaryDirectory() as extract_dir:
                    with zipfile.ZipFile(zp) as zf:
                        zf.extractall(extract_dir)
                    hits = list(Path(extract_dir).rglob("*.obj")) + list(
                        Path(extract_dir).rglob("*.ply")
                    )
                    if not hits:
                        raise RuntimeError(f"Archive {zname} contained no .obj/.ply mesh")
                    mdir = root / obj_id / "meshes"
                    mdir.mkdir(parents=True, exist_ok=True)
                    for hit in hits:
                        shutil.copy2(hit, mdir / hit.name)
                    for sib in hits[0].parent.iterdir():
                        if sib.suffix.lower() in (".mtl", ".png", ".jpg", ".jpeg"):
                            shutil.copy2(sib, mdir / sib.name)
                    for tex in Path(extract_dir).rglob("*.png"):
                        if not (mdir / tex.name).exists():
                            shutil.copy2(tex, mdir / tex.name)
                if idx % 10 == 0 or idx == len(missing):
                    print(f"[GSO Ingest] [{idx}/{len(missing)}] Prepared {obj_id}")

    from ..evaluation.benchmark_runner import render_gso_mesh_view

    pose_tag = (
        f".pose_az{input_azimuth_deg:g}_el{input_elevation_deg:g}"
        f"_eval_az{eval_azimuth_deg:g}_el{eval_elevation_deg:g}"
    )
    use_legacy_stamp = (
        input_azimuth_deg == 20.0
        and input_elevation_deg == 15.0
        and eval_azimuth_deg == 65.0
        and eval_elevation_deg == 15.0
    )

    rendered = 0
    for obj_id in target_ids:
        obj_dir = root / obj_id
        img_dir = obj_dir / "images"
        if (img_dir / pose_tag).exists() or (
            use_legacy_stamp
            and (img_dir / ".upright_v6").exists()
            and (img_dir / "000.png").exists()
        ):
            continue

        meshes = sorted((obj_dir / "meshes").glob("*.obj")) + sorted(
            (obj_dir / "meshes").glob("*.ply")
        )
        if not meshes:
            raise RuntimeError(f"No mesh found for {obj_id} in {obj_dir / 'meshes'}")

        rgba_000 = render_gso_mesh_view(
            meshes[0],
            azimuth_deg=input_azimuth_deg,
            elevation_deg=input_elevation_deg,
            resolution=input_resolution,
            return_rgba=True,
        )
        rgb_001 = render_gso_mesh_view(
            meshes[0],
            azimuth_deg=eval_azimuth_deg,
            elevation_deg=eval_elevation_deg,
            resolution=eval_resolution,
            return_rgba=False,
        )
        if rgba_000 is None or rgb_001 is None:
            raise RuntimeError(f"Failed rendering views for {obj_id}")

        img_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgba_000, mode="RGBA").save(img_dir / "000.png")
        Image.fromarray(rgb_001).save(img_dir / "001.png")
        (img_dir / pose_tag).write_text("ok\n", encoding="utf-8")
        if use_legacy_stamp:
            (img_dir / ".upright_v6").write_text("ok\n", encoding="utf-8")
        rendered += 1

    print(
        f"[GSO Ingest] Ready: {len(target_ids)} objects "
        f"(rendered {rendered} views at az={input_azimuth_deg:g}, el={input_elevation_deg:g})"
    )
    return target_ids
