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
FUEL_GSO_BASE = "https://fuel.gazebosim.org/1.0/GoogleResearch/models"
FUEL_FALLBACK_BASES = (
    FUEL_GSO_BASE,
    "https://fuel.gazebosim.org/1.0/OpenRobotics/models",
)


def _has_mesh_dir(obj_dir: Path) -> bool:
    meshes = obj_dir / "meshes"
    if not meshes.is_dir():
        return False
    return bool(list(meshes.glob("*.obj")) or list(meshes.glob("*.ply")))


def _download_fuel_zip(obj_id: str, dest_dir: Path) -> str:
    """Download an official GSO zip from Gazebo Fuel (trying GoogleResearch then OpenRobotics)."""
    import urllib.error
    import urllib.parse
    import urllib.request

    q = urllib.parse.quote(obj_id, safe="")
    out_zip = dest_dir / f"{obj_id}.zip"
    last_err: Exception | None = None
    for base in FUEL_FALLBACK_BASES:
        url = f"{base}/{q}/1/{q}.zip"
        if not url.startswith("https://"):
            raise ValueError(f"Refusing non-HTTPS URL: {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "image-to-3d-benchmark/1.0"})
        for attempt in range(1, 5):
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:  # nosec B310
                    out_zip.write_bytes(resp.read())
                return str(out_zip)
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code == 404:
                    print(f"[GSO Ingest] Fuel 404 at {url}; trying next owner")
                    break
                print(f"[GSO Ingest] Fuel retry {attempt}/4 for {obj_id}: {exc}")
            except Exception as exc:
                last_err = exc
                print(f"[GSO Ingest] Fuel retry {attempt}/4 for {obj_id}: {exc}")
    raise RuntimeError(f"Failed downloading {obj_id} from Gazebo Fuel") from last_err


def _extract_mesh_archive(zp: str, zname: str, obj_id: str, root: Path) -> None:
    with tempfile.TemporaryDirectory() as extract_dir:
        extract_root = Path(extract_dir).resolve()
        with zipfile.ZipFile(zp) as zf:
            for member in zf.infolist():
                target = (extract_root / member.filename).resolve()
                if not target.is_relative_to(extract_root):
                    raise ValueError(f"Unsafe path in archive {zname}: {member.filename}")
            zf.extractall(extract_dir)
        hits = sorted(list(extract_root.rglob("*.obj")) + list(extract_root.rglob("*.ply")))
        visual_hits = [h for h in hits if not h.stem.lower().endswith("_col")]
        if visual_hits:
            hits = visual_hits
        if not hits:
            raise RuntimeError(f"Archive {zname} contained no .obj/.ply mesh")
        mdir = root / obj_id / "meshes"
        mdir.mkdir(parents=True, exist_ok=True)
        for hit in hits:
            shutil.copy2(hit, mdir / hit.name)
        for sib in sorted(hits[0].parent.iterdir()):
            if sib.suffix.lower() in (
                ".mtl",
                ".png",
                ".jpg",
                ".jpeg",
            ) and not sib.stem.lower().endswith("_col"):
                shutil.copy2(sib, mdir / sib.name)
        for tex in extract_root.rglob("*.png"):
            if not (mdir / tex.name).exists():
                shutil.copy2(tex, mdir / tex.name)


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
        use_fuel_first = repo_id in (DEFAULT_GSO_REPO, "fuel")
        hf_api = None
        hf_rev = revision
        hf_token = os.environ.get("HF_TOKEN")

        def _ensure_hf_ready():
            nonlocal hf_api, hf_rev
            from huggingface_hub import HfApi, hf_hub_download

            if hf_api is None:
                hf_api = HfApi(token=hf_token)
                hf_rev = (
                    hf_rev
                    or getattr(hf_api.dataset_info(repo_id, token=hf_token), "sha", None)
                    or "main"
                )
                available_zips = {
                    f
                    for f in hf_api.list_repo_files(repo_id, repo_type="dataset", revision=hf_rev)
                    if f.endswith(".zip")
                }
                absent = [oid for oid in missing if f"{oid}.zip" not in available_zips]
                if absent:
                    raise RuntimeError(f"GSO zips missing upstream in {repo_id}: {absent}")
            return hf_hub_download

        with tempfile.TemporaryDirectory(prefix="gso_zips_") as zip_cache:
            zip_cache_dir = Path(zip_cache)
            for idx, obj_id in enumerate(missing, start=1):
                zname = f"{obj_id}.zip"
                zp: str | None = None
                if use_fuel_first:
                    try:
                        zp = _download_fuel_zip(obj_id, zip_cache_dir)
                    except Exception as fuel_exc:
                        print(
                            f"[GSO Ingest] Fuel failed for {obj_id}, falling back to {repo_id}: {fuel_exc}"
                        )
                if zp is None:
                    hf_hub_download = _ensure_hf_ready()
                    last_err: Exception | None = None
                    for attempt in range(1, 5):
                        try:
                            zp = hf_hub_download(
                                repo_id,
                                zname,
                                repo_type="dataset",
                                revision=hf_rev,
                                local_dir=zip_cache,
                                token=hf_token,
                            )
                            break
                        except Exception as exc:
                            last_err = exc
                            print(f"[GSO Ingest] retry {attempt}/4 for {zname}: {exc}")
                    if zp is None:
                        raise RuntimeError(f"Failed downloading {zname}") from last_err

                _extract_mesh_archive(zp, zname, obj_id, root)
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
