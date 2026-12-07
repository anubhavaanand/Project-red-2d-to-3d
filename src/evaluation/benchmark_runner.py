"""
Unified Benchmark Runner — executes engines over GSO samples and computes
3D geometric + 2D perceptual + hardware efficiency metrics.
"""

from __future__ import annotations

import gc
import json
import signal
import time
import traceback
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image

from ..data.manifests import load_manifest
from ..data.object_ids import load_object_ids
from ..engines.base import AbstractEngine, Mesh3D, ReconstructionResult
from ..preprocessing.background_removal import BackgroundRemover
from .metrics import (
    compute_chamfer_distance,
    compute_f_score,
    compute_lpips,
    compute_psnr,
    normalize_point_cloud,
)
from .psnr_lpips import compute_ssim

GSO_ZUP_TO_YUP_4X4 = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float32,
)


@dataclass
class GSOSample:
    sample_id: str
    image_path: Path
    gt_mesh_path: Path | None = None
    gt_novel_Views: list[Path] = field(default_factory=list)
    gt_points: np.ndarray | None = None
    gt_colors: np.ndarray | None = None
    regime: str | None = None


# EVAL-13: the ICP search subsamples both clouds to this many points, while the
# reported metrics use 10,000. Exposed so it can be raised or documented; the
# default reproduces the published v1.0 numbers exactly.
ALIGNMENT_SUBSAMPLE_POINTS = 2048


class EmptyAlignmentError(RuntimeError):
    """EVAL-14: raised when alignment cannot run because an input is empty."""


def _srgb_encode_u8(rgb: np.ndarray) -> np.ndarray:
    """Encode linear-light RGB bytes to sRGB.

    pyrender's fragment shader writes linear values into a framebuffer that is
    not sRGB-tagged, so the native-UV *texture* path lands ~gamma 2.2 too dark
    (measured 121 vs 186 foreground on the same GSO mesh). The vertex-color path
    already arrives in display space, so the encode is applied only to textured
    renders. White background (255) stays 255.
    """
    x = np.clip(np.asarray(rgb, dtype=np.float32) / 255.0, 0.0, 1.0)
    y = np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)
    return np.clip(y * 255.0 + 0.5, 0, 255).astype(np.uint8)


@contextmanager
def _offscreen_renderer(width: int, height: int):
    """Yield a pyrender OffscreenRenderer and always release the GL context.

    EVAL-15: a new renderer was created per render and ``delete()`` was not in a
    ``finally``, so an exception inside ``render()`` leaked the EGL/GL context and
    long runs exhausted them. Always delete on exit.
    """
    import pyrender

    renderer = pyrender.OffscreenRenderer(width, height)
    try:
        yield renderer
    finally:
        try:
            renderer.delete()
        except Exception as e:
            print(f"[render] renderer.delete() failed: {type(e).__name__}: {e}")


def _ensure_pyopengl_compat() -> None:
    """
    Fix PyOpenGL 3.1.0 compatibility on Python 3.12+ / 3.13 where
    ctypes.byref(...) (_ctypes.CArgObject) is not matched in ArrayDatatype.getRegistry(),
    causing glGenTextures(1) (used by pyrender UV texture uploads) to raise:
    `TypeError: No array-type handler for type _ctypes.type (value: <cparam 'P'>) registered`.
    """
    try:
        import ctypes

        from OpenGL.arrays import arraydatatype, ctypesparameters

        cparam_type = type(ctypes.byref(ctypes.c_uint(0)))
        reg = arraydatatype.ArrayDatatype.getRegistry()
        if cparam_type not in reg:
            handler = ctypesparameters.CtypesParameterHandler()
            reg[cparam_type] = handler
            try:
                reg.register(handler, [cparam_type])
            except Exception:
                pass
    except Exception:
        pass


# EVAL-35: the patch used to run at import time, which is an import side effect
# and can mask a genuinely broken OpenGL install. It is now called explicitly
# before the first render (see _offscreen_renderer call sites).


def _find_gso_texture_image(tm, mesh_path: str | Path | None = None) -> Image.Image | None:
    vis = getattr(tm, "visual", None)
    mat = getattr(vis, "material", None) if vis is not None else None
    img = None
    if mat is not None:
        if getattr(mat, "image", None) is not None:
            img = mat.image
        elif getattr(mat, "baseColorTexture", None) is not None:
            img = mat.baseColorTexture

    if img is None and mesh_path is not None:
        mp = Path(mesh_path)
        for sr in [mp.parent, mp.parent.parent]:
            if not sr.exists():
                continue
            # Only accept known texture names (not arbitrary numbered views)
            for cand in (
                list(sr.glob("texture.png"))
                + list(sr.glob("texture.jpg"))
                + list(sr.glob("material.png"))
                + list(sr.glob("material.jpg"))
                + list(sr.glob("diffuse.png"))
                + list(sr.glob("diffuse.jpg"))
                + list(sr.glob("albedo.png"))
                + list(sr.glob("albedo.jpg"))
            ):
                try:
                    img = Image.open(cand)
                    img.load()
                    break
                except Exception:
                    pass
            if img is not None:
                break
    return img


def bake_texture_to_vertices(tm, mesh_path: str | Path | None = None):
    import trimesh

    vis = getattr(tm, "visual", None)
    if vis is None:
        return None
    if getattr(vis, "kind", None) == "vertex" and getattr(vis, "vertex_colors", None) is not None:
        return vis

    uv = getattr(vis, "uv", None)
    img = _find_gso_texture_image(tm, mesh_path=mesh_path)

    if uv is None or len(uv) != len(tm.vertices) or img is None:
        # Return None to signal texture baking failure (caller should handle)
        return None

    im = np.asarray(img.convert("RGBA"), dtype=np.float32)
    h, w = im.shape[:2]
    u = np.clip(np.nan_to_num(uv[:, 0], nan=0.5), 0.0, 1.0)
    v = np.clip(np.nan_to_num(uv[:, 1], nan=0.5), 0.0, 1.0)
    fx = u * (w - 1)
    fy = (1.0 - v) * (h - 1)
    x0 = np.clip(np.floor(fx).astype(np.int32), 0, w - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y0 = np.clip(np.floor(fy).astype(np.int32), 0, h - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    wx = (fx - x0)[..., None]
    wy = (fy - y0)[..., None]
    c00 = im[y0, x0]
    c10 = im[y0, x1]
    c01 = im[y1, x0]
    c11 = im[y1, x1]
    c = (
        (1.0 - wx) * (1.0 - wy) * c00
        + wx * (1.0 - wy) * c10
        + (1.0 - wx) * wy * c01
        + wx * wy * c11
    )
    return trimesh.visual.ColorVisuals(
        mesh=tm, vertex_colors=np.clip(c.round(), 0, 255).astype(np.uint8)
    )


def _validate_against_manifest(root: Path, manifest_path: str | Path) -> list[str]:
    """DATA-07: check the dataset on disk against the recorded manifest.

    Returns the manifest's object_ids on success. Raises RuntimeError when the
    manifest is unreadable, disagrees with its own declared count, lists an object
    the dataset does not have, or is missing an object the dataset does have.
    """
    path = Path(manifest_path)
    manifest = load_manifest(path)
    ids = list(manifest["object_ids"])

    on_disk = {d.name for d in root.iterdir() if d.is_dir()} if root.is_dir() else set()
    missing = [o for o in ids if o not in on_disk]
    if missing:
        raise RuntimeError(
            f"[GSO Loader] {len(missing)} of {len(ids)} manifest objects are absent "
            f"from {root}: {missing[:10]}"
        )
    unlisted = sorted(on_disk - set(ids))
    if unlisted:
        print(
            f"[GSO Loader] NOTE: {len(unlisted)} dataset object(s) are not in the "
            f"manifest and will not be evaluated: {unlisted[:10]}"
        )

    version = manifest.get("version")
    print(
        f"[GSO Loader] manifest {path.name} (version {version}) matches: {len(ids)} objects present"
    )
    return list(ids)


def load_gso_samples(
    dataset_path: str | Path,
    num_samples: int = 100,
    num_gt_points: int = 10000,
    object_ids: list[str] | None = None,
    manifest_path: str | Path | None = None,
) -> list[GSOSample]:
    import trimesh

    root = Path(dataset_path)
    if not root.exists():
        # EVAL-36: return an empty list and the caller raised a generic
        # "no valid samples" RuntimeError, so a typo in the path only showed up
        # in stdout. Raise FileNotFoundError with the path instead.
        raise FileNotFoundError(f"[GSO Loader] dataset path not found: {root}")

    # DATA-07: the manifest used to be a dead file — the loader scanned
    # directories and never read it, so it could drift from the dataset silently.
    # When a manifest is supplied, validate the dataset against it before use.
    manifest_ids: list[str] | None = None
    regimes_map: dict[str, str] = {}
    if manifest_path is not None:
        manifest_ids = _validate_against_manifest(root, manifest_path)
        raw_regimes = load_manifest(manifest_path).get("regimes")
        if isinstance(raw_regimes, dict):
            regimes_map = {str(k): str(v) for k, v in raw_regimes.items()}

    samples: list[GSOSample] = []
    # DATA-07: when a manifest is supplied, drive the run from its object_ids so
    # the recorded selection is what actually gets evaluated.
    if object_ids is None and manifest_ids:
        object_ids = manifest_ids[:num_samples]
        print(f"[GSO Loader] using manifest {manifest_path} ({len(object_ids)} objects)")

    if object_ids:
        _missing = [o for o in object_ids if not (root / o).is_dir()]
        if _missing:
            raise RuntimeError(f"[GSO Loader] requested objects absent from dataset: {_missing}")
        # EVAL-12: num_samples is an upper cap; truncate excess explicit IDs with
        # a warning, while allowing smaller explicit lists cleanly.
        if len(object_ids) > num_samples:
            print(
                f"[GSO Loader] WARNING: {len(object_ids)} object_ids provided, "
                f"truncating to num_samples={num_samples}"
            )
            object_ids = object_ids[:num_samples]
        obj_dirs = [root / o for o in object_ids]
        print(f"[GSO Loader] using explicit object_ids ({len(obj_dirs)}): {object_ids}")
    else:
        # Check for handpicked.txt (curated set) first
        handpicked_path = Path(__file__).parent.parent.parent / "handpicked.txt"
        if not handpicked_path.exists():
            handpicked_path = Path("/home/anubhavanand/Desktop/reasearch papers/handpicked.txt")

        if handpicked_path.exists():
            # DATA-01: one shared parser, so '#' comments and blank lines are
            # handled identically here and in the selector.
            object_ids = load_object_ids(handpicked_path)
            _missing = [o for o in object_ids if not (root / o).is_dir()]
            if _missing:
                print(
                    f"[GSO Loader] WARNING: {len(_missing)} handpicked objects not found in dataset"
                )
            obj_dirs = [root / o for o in object_ids if (root / o).is_dir()][:num_samples]
            print(f"[GSO Loader] using handpicked.txt ({len(obj_dirs)} objects)")
        else:
            obj_dirs = sorted([d for d in root.iterdir() if d.is_dir()])[:num_samples]
            print(
                f"[GSO Loader] WARNING: No handpicked.txt found, using alphabetical order ({len(obj_dirs)} objects)"
            )

    for obj_dir in obj_dirs:
        if (obj_dir / "images" / "000.png").exists():
            image_path = obj_dir / "images" / "000.png"
            novel_views = (
                [obj_dir / "images" / "001.png"]
                if (obj_dir / "images" / "001.png").exists()
                else []
            )
        else:
            img_candidates = (
                list((obj_dir / "images").glob("*.png"))
                + list((obj_dir / "thumbnails").glob("*.jpg"))
                + list((obj_dir / "thumbnails").glob("*.png"))
                + list(obj_dir.glob("*.png"))
                + list(obj_dir.glob("*.jpg"))
            )
            if not img_candidates:
                continue
            image_path = sorted(img_candidates)[0]
            novel_views = sorted(img_candidates)[1:5]

        mesh_candidates = (
            sorted((obj_dir / "meshes").glob("*.obj"))
            + sorted((obj_dir / "meshes").glob("*.ply"))
            + sorted(obj_dir.glob("*.obj"))
            + sorted(obj_dir.glob("*.ply"))
        )
        visual_meshes = [m for m in mesh_candidates if not m.stem.lower().endswith("_col")]
        ordered_meshes = visual_meshes or mesh_candidates
        gt_mesh_path = ordered_meshes[0] if ordered_meshes else None

        gt_points = None
        gt_colors = None
        if gt_mesh_path and gt_mesh_path.exists():
            try:
                mesh = trimesh.load(str(gt_mesh_path), force="mesh")
                mesh.apply_transform(GSO_ZUP_TO_YUP_4X4)
                try:
                    cvis = bake_texture_to_vertices(mesh, gt_mesh_path)
                    if cvis is not None:
                        mesh.visual = cvis
                except Exception:
                    pass
                pts, face_idx = trimesh.sample.sample_surface(mesh, num_gt_points)
                gt_points = normalize_point_cloud(np.array(pts, dtype=np.float32))
                if (
                    getattr(mesh.visual, "kind", None) == "vertex"
                    and getattr(mesh.visual, "vertex_colors", None) is not None
                ):
                    vc = np.asarray(mesh.visual.vertex_colors[:, :3], dtype=np.float32)
                    if vc.max() > 1.05:
                        vc = vc / 255.0
                    face_colors = vc[mesh.faces[face_idx]].mean(axis=1).astype(np.float32)
                    # EVAL-37: if the per-face colour count does not match the
                    # sampled point count, gt_colors is silently ignored downstream,
                    # disabling colour-aware alignment with no warning. Log it.
                    if len(face_colors) != len(gt_points):
                        print(
                            f"[GSO Loader] WARNING: gt_colors length {len(face_colors)} != "
                            f"gt_points length {len(gt_points)} for {obj_dir.name}; "
                            f"colour-aware alignment will be disabled for this sample"
                        )
                    else:
                        gt_colors = face_colors
            except Exception as e:
                print(f"[GSO Loader] Failed to sample mesh {gt_mesh_path}: {e}")

        samples.append(
            GSOSample(
                sample_id=obj_dir.name,
                image_path=image_path,
                gt_mesh_path=gt_mesh_path,
                gt_novel_Views=novel_views,
                gt_points=gt_points,
                gt_colors=gt_colors,
                regime=regimes_map.get(obj_dir.name),
            )
        )

    if object_ids:
        _loaded = {sm.sample_id for sm in samples}
        _dropped = [o for o in object_ids if o not in _loaded]
        if _dropped:
            raise RuntimeError(
                f"[GSO Loader] {len(_dropped)} of {len(object_ids)} requested objects produced no sample "
                f"(no usable input image and/or unreadable mesh): {_dropped}"
            )
    print(f"[GSO Loader] Loaded {len(samples)} samples from {root}.")
    return samples


# EVAL-40: the alignment protocol parameters were hardcoded in align_mesh_to_gt,
# so reproducing an old run meant editing library code. Freeze them here with the
# values that produced the published v1.0 numbers.
@dataclass(frozen=True)
class ProtocolConfig:
    """Frozen evaluation-protocol parameters (defaults = published v1.0)."""

    num_surface_points: int = 10000
    icp_iterations: int = 5
    alignment_yaw_steps: int = 12
    visual_yaw_steps: int = 24
    # EVAL-38 / EVAL-39: expose previously magic visual-alignment constants.
    upright_cos_threshold: float = 0.82
    color_penalty_weight: float = 0.12
    use_vis_transform_for_metrics: bool = False
    include_input_view_metrics: bool = False
    single_gamma: bool = False
    geometry_only: bool = False


DEFAULT_PROTOCOL = ProtocolConfig()


def _normalize_vertices_robust(verts: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    v = np.asarray(verts, dtype=np.float32)
    if len(v) == 0:
        return v, np.zeros(3, dtype=np.float32), 1.0
    bbox_center = 0.5 * (v.min(axis=0) + v.max(axis=0))
    vc = v - bbox_center
    radii = np.linalg.norm(vc, axis=1)
    scale = float(np.percentile(radii, 99.5))
    if scale < 1e-8:
        scale = float(radii.max()) if len(radii) > 0 else 1.0
    return vc / (scale + 1e-8), bbox_center, scale


def _candidate_rotations(n_yaw: int = 12) -> list[np.ndarray]:
    base_orientations = [
        np.eye(3, dtype=np.float32),
        np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float32),
        np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float32),
        np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float32),
        np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], dtype=np.float32),
        np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float32),
    ]
    rots = []
    for base in base_orientations:
        for i in range(n_yaw):
            angle = 2.0 * np.pi * i / n_yaw
            ca, sa = np.cos(angle), np.sin(angle)
            ry = np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]], dtype=np.float32)
            rots.append(ry @ base)
    return rots


def _upright_yaw_rotations(n_yaw: int = 24) -> list[np.ndarray]:
    """
    Generate upright candidate rotations combining full 360-deg Y-axis yaw search
    with small camera-elevation pitch adjustments (-15, 0, +15 deg around X/Z)
    so slight camera pitch differences between engines and GT are aligned without
    ever flipping an object upside-down or 90-deg sideways.
    """
    pitch_angles = [0.0, np.radians(-15.0), np.radians(15.0)]
    pitch_bases = [np.eye(3, dtype=np.float32)]
    for pa in pitch_angles[1:]:
        cp, sp = np.cos(pa), np.sin(pa)
        pitch_bases.append(
            np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float32)
        )
        pitch_bases.append(
            np.array([[cp, -sp, 0.0], [sp, cp, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        )

    rots = []
    for i in range(n_yaw):
        angle = 2.0 * np.pi * i / n_yaw
        ca, sa = np.cos(angle), np.sin(angle)
        ry = np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]], dtype=np.float32)
        for pb in pitch_bases:
            rots.append(ry @ pb)
    return rots


def align_mesh_to_gt(
    mesh: Mesh3D,
    gt_points: np.ndarray,
    num_points: int | None = None,
    n_iter: int | None = None,
    gt_colors: np.ndarray | None = None,
    subsample_points: int = ALIGNMENT_SUBSAMPLE_POINTS,
    protocol: ProtocolConfig = DEFAULT_PROTOCOL,
) -> tuple[Mesh3D, np.ndarray]:
    import trimesh
    from scipy.spatial import cKDTree

    # EVAL-40: explicit arguments still win; otherwise use the frozen protocol.
    if num_points is None:
        num_points = protocol.num_surface_points
    if n_iter is None:
        n_iter = protocol.icp_iterations

    norm_verts, _, _ = _normalize_vertices_robust(mesh.vertices)
    tm_norm = trimesh.Trimesh(vertices=norm_verts, faces=mesh.faces, process=False)
    pred_pts, pred_face_idx = trimesh.sample.sample_surface(tm_norm, num_points)
    pred_pts = normalize_point_cloud(np.array(pred_pts, dtype=np.float32))

    pred_cols = None
    if mesh.vertex_colors is not None and len(mesh.vertex_colors) == len(norm_verts):
        vc = np.asarray(mesh.vertex_colors[:, :3], dtype=np.float32)
        if vc.max() > 1.05:
            vc = vc / 255.0
        pred_cols = vc[mesh.faces[pred_face_idx]].mean(axis=1).astype(np.float32)

    gt = np.asarray(gt_points, dtype=np.float32)
    # EVAL-14: an empty prediction or GT makes sub_n == 0, and cKDTree raises
    # on an empty array. Surface it as a typed failure the runner can record,
    # instead of an unhandled exception mid-run.
    if len(pred_pts) == 0 or len(gt) == 0:
        raise EmptyAlignmentError(
            f"cannot align: empty input (pred_pts={len(pred_pts)}, gt={len(gt)})"
        )
    sub_n = min(subsample_points, len(pred_pts), len(gt))
    rng = np.random.default_rng(0)
    p_idx = rng.choice(len(pred_pts), sub_n, replace=False)
    g_idx = rng.choice(len(gt), sub_n, replace=False)
    p_sub = pred_pts[p_idx]
    g_sub = gt[g_idx]
    p_col_sub = pred_cols[p_idx] if pred_cols is not None else None
    g_col_sub = (
        np.asarray(gt_colors, dtype=np.float32)[g_idx]
        if (gt_colors is not None and len(gt_colors) == len(gt))
        else None
    )
    gt_tree = cKDTree(g_sub)

    best_cd = float("inf")
    best_R = np.eye(3, dtype=np.float32)
    best_t = np.zeros(3, dtype=np.float32)

    for R_init in _candidate_rotations(protocol.alignment_yaw_steps):
        R_total = R_init.copy()
        t_total = np.zeros(3, dtype=np.float32)
        pts = p_sub @ R_total.T

        for _ in range(n_iter):
            _, idx = gt_tree.query(pts, k=1, workers=-1)
            matched = g_sub[idx]
            p_mean = pts.mean(axis=0)
            m_mean = matched.mean(axis=0)
            H = (pts - p_mean).T @ (matched - m_mean)
            U, _, Vt = np.linalg.svd(H)
            d = np.linalg.det(Vt.T @ U.T)
            D = np.diag([1.0, 1.0, 1.0 if d > 0 else -1.0]).astype(np.float32)
            R_step = (Vt.T @ D @ U.T).astype(np.float32)
            t_step = m_mean - (p_mean @ R_step.T)

            pts = (pts @ R_step.T) + t_step
            R_total = R_step @ R_total
            t_total = (t_total @ R_step.T) + t_step

        d_p2g, _ = gt_tree.query(pts, k=1, workers=-1)
        p_tree = cKDTree(pts)
        d_g2p, _ = p_tree.query(g_sub, k=1, workers=-1)
        cd = float(np.mean(d_p2g) + np.mean(d_g2p))
        if cd < best_cd:
            best_cd = cd
            best_R = R_total
            best_t = t_total

    # Upright-locked + color-aware alignment for visual mesh rendering so novel views
    # never flip upside-down, 90-deg sideways, or 180-deg backwards on symmetric shapes.
    best_vis_score = float("inf")
    best_R_vis = np.eye(3, dtype=np.float32)
    best_t_vis = np.zeros(3, dtype=np.float32)
    for R_init in _upright_yaw_rotations(protocol.visual_yaw_steps):
        R_total = R_init.copy()
        t_total = np.zeros(3, dtype=np.float32)
        pts = p_sub @ R_total.T

        for _ in range(n_iter):
            _, idx = gt_tree.query(pts, k=1, workers=-1)
            matched = g_sub[idx]
            p_mean = pts.mean(axis=0)
            m_mean = matched.mean(axis=0)
            H = (pts - p_mean).T @ (matched - m_mean)
            U, _, Vt = np.linalg.svd(H)
            d = np.linalg.det(Vt.T @ U.T)
            D = np.diag([1.0, 1.0, 1.0 if d > 0 else -1.0]).astype(np.float32)
            R_step = (Vt.T @ D @ U.T).astype(np.float32)
            R_cand = R_step @ R_total
            if R_cand[1, 1] < protocol.upright_cos_threshold:
                break
            t_step = m_mean - (p_mean @ R_step.T)
            pts = (pts @ R_step.T) + t_step
            R_total = R_cand
            t_total = (t_total @ R_step.T) + t_step

        d_p2g, idx_p2g = gt_tree.query(pts, k=1, workers=-1)
        p_tree = cKDTree(pts)
        d_g2p, idx_g2p = p_tree.query(g_sub, k=1, workers=-1)
        cd_vis = float(np.mean(d_p2g) + np.mean(d_g2p))
        col_pen = 0.0
        if p_col_sub is not None and g_col_sub is not None:
            c_p2g = float(np.mean(np.linalg.norm(p_col_sub - g_col_sub[idx_p2g], axis=1)))
            c_g2p = float(np.mean(np.linalg.norm(g_col_sub - p_col_sub[idx_g2p], axis=1)))
            col_pen = protocol.color_penalty_weight * (c_p2g + c_g2p)
        score = cd_vis + col_pen
        if score < best_vis_score:
            best_vis_score = score
            best_R_vis = R_total
            best_t_vis = t_total

    # EVAL-02 gate (#384): by default score 3D geometry under the minimum-CD
    # 72-pose transform (best_R, best_t), while orienting visual renders upright.
    metric_R, metric_t = (
        (best_R_vis, best_t_vis) if protocol.use_vis_transform_for_metrics else (best_R, best_t)
    )
    aligned_pts = (pred_pts @ metric_R.T) + metric_t
    aligned_verts = (norm_verts @ best_R_vis.T) + best_t_vis
    aligned_mesh = Mesh3D(
        vertices=aligned_verts.astype(np.float32),
        faces=mesh.faces,
        vertex_colors=mesh.vertex_colors,
        uv_coords=getattr(mesh, "uv_coords", None),
        texture_map=getattr(mesh, "texture_map", None),
    )
    return aligned_mesh, aligned_pts.astype(np.float32)


def make_camera_pose(
    azimuth_deg: float, elevation_deg: float = 15.0, distance: float = 2.45
) -> np.ndarray:
    az = np.radians(azimuth_deg)
    el = np.radians(elevation_deg)
    cam_pos = np.array(
        [
            distance * np.cos(el) * np.sin(az),
            distance * np.sin(el),
            distance * np.cos(el) * np.cos(az),
        ],
        dtype=np.float32,
    )
    forward = -cam_pos / (np.linalg.norm(cam_pos) + 1e-8)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right) + 1e-8
    up = np.cross(right, forward)
    pose = np.eye(4, dtype=np.float32)
    pose[:3, 0] = right
    pose[:3, 1] = up
    pose[:3, 2] = -forward
    pose[:3, 3] = cam_pos
    return pose


def _add_three_point_lights(
    scene, azimuth_deg: float, elevation_deg: float, distance: float
) -> np.ndarray:
    import pyrender

    key_pose = make_camera_pose(azimuth_deg, elevation_deg, distance)
    fill_pose = make_camera_pose(azimuth_deg - 55.0, elevation_deg + 10.0, distance)
    rim_pose = make_camera_pose(azimuth_deg + 145.0, elevation_deg + 25.0, distance)
    scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=0.85), pose=key_pose)
    scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=0.35), pose=fill_pose)
    scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=0.25), pose=rim_pose)
    return key_pose


def render_novel_view_same_bg(
    mesh: Mesh3D,
    azimuth_deg: float = 65.0,
    elevation_deg: float = 15.0,
    distance: float = 2.45,
    resolution: int = 256,
    white_bg: bool = True,
    already_normalized: bool = False,
    trust_already_normalized: bool = False,
    single_gamma: bool = False,
) -> np.ndarray | None:
    try:
        _ensure_pyopengl_compat()
        import pyrender
        import trimesh

        raw_v = np.asarray(mesh.vertices, dtype=np.float32)
        max_r = (
            float(np.linalg.norm(raw_v - raw_v.mean(axis=0), axis=1).max())
            if len(raw_v) > 0
            else 1.0
        )
        # EVAL-05 / benchmark freeze: the published v1.0 numbers came from this
        # heuristic, which silently re-normalises a mesh it thinks is already
        # normalised (radius outside 0.6..1.6). That reframes some meshes and
        # moves PSNR/LPIPS for reasons unrelated to reconstruction quality.
        # Default keeps the heuristic; opt in to trusting the flag.
        if already_normalized and trust_already_normalized:
            verts = raw_v
        elif not already_normalized or max_r < 0.6 or max_r > 1.6:
            verts, _, _ = _normalize_vertices_robust(raw_v)
        else:
            verts = raw_v

        # EVAL-04: mesh vertices are normalised by _normalize_vertices_robust
        # (bbox centre + 99.5th-percentile radius) while sampled points are
        # re-normalised by normalize_point_cloud (mean centre + 99.5th-percentile
        # radius). The centres differ, so the rendered mesh and the scored cloud
        # are not exactly the same scale. Assert the rendered mesh landed in a
        # sane range rather than letting a mis-scaled render pass silently.
        if len(verts):
            render_radius = float(np.linalg.norm(verts - verts.mean(axis=0), axis=1).max())
            if render_radius > 10.0:
                print(
                    f"[render] WARNING: mesh radius {render_radius:.2f} is far "
                    "outside the unit sphere; render may be mis-scaled"
                )

        uv_coords = getattr(mesh, "uv_coords", None)
        tex_map = getattr(mesh, "texture_map", None)
        use_native_uv = (
            uv_coords is not None and tex_map is not None and len(uv_coords) == len(verts)
        )

        # EVAL-36: pyrender's mesh.frag already applies pow(color, 1/2.2) at the
        # end of every fragment (site-packages/pyrender/shaders/mesh.frag:446), so
        # calling _srgb_encode_u8 on top of that frame is a *second* transfer
        # function. The legacy default keeps that double encode so the frozen
        # v1.0 numbers are bit-reproducible; single_gamma=True removes it on the
        # vertex-colour path (the native-UV path measured against real photos
        # needs the encode and is left alone).
        vc_lin = None
        if (
            not use_native_uv
            and mesh.vertex_colors is not None
            and len(mesh.vertex_colors) == len(verts)
        ):
            vc = np.asarray(mesh.vertex_colors, dtype=np.float32)[:, :3]
            if vc.max() > 1.05:
                vc = vc / 255.0
            vc_srgb = np.clip(vc, 0.0, 1.0)
            # pyrender's mesh.frag applies srgb_to_linear (pow(c, 2.2)) to base_color_texture
            # but NOT to vertex colors (color_0), and then applies pow(color, 1/2.2) at output.
            # Pre-converting sRGB vertex colors to linear RGB via pow(c, 2.2) eliminates the
            # double-gamma washout and matches the UV-texture shading curve identically.
            vc_lin = (vc_srgb**2.2).astype(np.float32)

        tm = trimesh.Trimesh(
            vertices=verts,
            faces=mesh.faces,
            process=False,
        )
        try:
            tm.fix_normals()
        except Exception:
            pass

        if use_native_uv:
            tm.visual = trimesh.visual.TextureVisuals(
                uv=np.asarray(uv_coords, dtype=np.float32), image=tex_map
            )
            mat = pyrender.MetallicRoughnessMaterial(
                baseColorFactor=[1.0, 1.0, 1.0, 1.0],
                baseColorTexture=tex_map.convert("RGBA")
                if hasattr(tex_map, "convert")
                else tex_map,
                metallicFactor=0.0,
                roughnessFactor=1.0,
                alphaMode="OPAQUE",
                doubleSided=True,
            )
            pm = pyrender.Mesh.from_trimesh(tm, material=mat, smooth=False)
        else:
            pm = pyrender.Mesh.from_trimesh(tm, smooth=False)
            for p in pm.primitives:
                if vc_lin is not None and len(tm.faces) > 0:
                    p.color_0 = vc_lin[tm.faces].reshape((-1, 3))
                if p.material is not None:
                    p.material.baseColorFactor = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
                    p.material.metallicFactor = 0.0
                    p.material.roughnessFactor = 1.0
                    p.material.alphaMode = "OPAQUE"
                    p.material.doubleSided = True

        scene = pyrender.Scene(
            ambient_light=np.array([0.45, 0.45, 0.45]),
            bg_color=np.array([1.0, 1.0, 1.0, 1.0] if white_bg else [0.0, 0.0, 0.0, 1.0]),
        )
        scene.add(pm)

        camera_pose = _add_three_point_lights(scene, azimuth_deg, elevation_deg, distance)
        camera = pyrender.PerspectiveCamera(yfov=np.radians(49.1))
        scene.add(camera, pose=camera_pose)

        with _offscreen_renderer(resolution * 2, resolution * 2) as r:
            color, depth = r.render(scene, flags=pyrender.RenderFlags.SKIP_CULL_FACES)
        if white_bg:
            color = color.copy()
            color[depth == 0] = 255
        color = np.array(Image.fromarray(color).resize((resolution, resolution), Image.LANCZOS))
        if use_native_uv:
            # The native-UV path lands ~gamma 2.2 too dark without this encode
            # (measured against real input photos), so it always runs.
            color = _srgb_encode_u8(color)
        elif not single_gamma:
            # Legacy default: vertex colours were already push-pulled through
            # vc_srgb**2.2 and pyrender's 1/2.2, so this is a second encode.
            # Kept byte-identical for the v1.0 benchmark freeze (EVAL-36).
            color = _srgb_encode_u8(color)
        return color
    except Exception as e:
        print(f"[Renderer] pyrender failed ({e}). Skipping 2D perceptual metrics.")
        return None


def render_gso_mesh_view(
    mesh_path: str | Path,
    azimuth_deg: float = 65.0,
    elevation_deg: float = 15.0,
    distance: float = 2.45,
    resolution: int = 256,
    return_rgba: bool = False,
    single_gamma: bool = False,
) -> np.ndarray | None:
    """Render a GSO ground-truth mesh preserving its native 4096x4096 UV texture map."""
    try:
        _ensure_pyopengl_compat()
        import pyrender
        import trimesh

        tm = trimesh.load(str(mesh_path), force="mesh")
        if tm is None or len(tm.faces) == 0:
            return None
        tm.apply_transform(GSO_ZUP_TO_YUP_4X4)
        verts, _, _ = _normalize_vertices_robust(np.asarray(tm.vertices, dtype=np.float32))
        tm.vertices = verts
        try:
            tm.fix_normals()
        except Exception:
            pass

        tex_img = _find_gso_texture_image(tm, mesh_path=mesh_path)
        vis = getattr(tm, "visual", None)
        uv = getattr(vis, "uv", None) if vis is not None else None

        if uv is not None and len(uv) == len(tm.vertices) and tex_img is not None:
            # Attach UV and texture to trimesh visual before rendering
            import trimesh.visual

            tm.visual = trimesh.visual.TextureVisuals(uv=uv, image=tex_img.convert("RGBA"))
            mat = pyrender.MetallicRoughnessMaterial(
                baseColorFactor=[1.0, 1.0, 1.0, 1.0],
                baseColorTexture=tex_img.convert("RGBA"),
                metallicFactor=0.0,
                roughnessFactor=1.0,
                alphaMode="OPAQUE",
                doubleSided=True,
            )
            pm = pyrender.Mesh.from_trimesh(tm, material=mat, smooth=False)
        else:
            cvis = bake_texture_to_vertices(tm, mesh_path=mesh_path)
            vcols = None
            if cvis is not None and getattr(cvis, "vertex_colors", None) is not None:
                vcols = np.asarray(cvis.vertex_colors)[:, :3]
            gt_mesh = Mesh3D(
                vertices=np.asarray(tm.vertices, dtype=np.float32),
                faces=np.asarray(tm.faces, dtype=np.int64),
                vertex_colors=vcols,
            )
            rgb = render_novel_view_same_bg(
                gt_mesh,
                azimuth_deg=azimuth_deg,
                elevation_deg=elevation_deg,
                distance=distance,
                resolution=resolution,
                white_bg=True,
                already_normalized=True,
                single_gamma=single_gamma,
            )
            if rgb is None or not return_rgba:
                return rgb
            alpha = (np.any(rgb < 254, axis=-1).astype(np.uint8) * 255)[..., None]
            return np.concatenate([rgb, alpha], axis=-1)

        scene = pyrender.Scene(
            ambient_light=np.array([0.45, 0.45, 0.45]),
            bg_color=np.array([1.0, 1.0, 1.0, 1.0]),
        )
        scene.add(pm)

        camera_pose = _add_three_point_lights(scene, azimuth_deg, elevation_deg, distance)
        scene.add(pyrender.PerspectiveCamera(yfov=np.radians(49.1)), pose=camera_pose)

        with _offscreen_renderer(resolution * 2, resolution * 2) as r:
            color, depth = r.render(scene, flags=pyrender.RenderFlags.SKIP_CULL_FACES)
        color = color.copy()
        color[depth == 0] = 255
        # Native-UV path renders in linear light; encode once to display space.
        color = _srgb_encode_u8(color)
        if return_rgba:
            alpha = ((depth > 0).astype(np.uint8) * 255)[..., None]
            rgba_hi = np.concatenate([color, alpha], axis=-1)
            return np.array(
                Image.fromarray(rgba_hi, mode="RGBA").resize(
                    (resolution, resolution), Image.LANCZOS
                )
            )
        return np.array(Image.fromarray(color).resize((resolution, resolution), Image.LANCZOS))
    except Exception as e:
        print(f"[GT Renderer] failed ({e})")
        return None


render_novel_view = render_novel_view_same_bg


class BenchmarkRunner:
    def __init__(
        self,
        dataset_path: str | Path,
        engines: list[AbstractEngine],
        num_samples: int = 100,
        num_points: int = 10000,
        output_dir: str | Path = "outputs",
        object_ids: list[str] | None = None,
        resume_json_path: str | Path | None = None,
        save_mesh_limit: int = 100,
        max_wall_minutes: float | None = None,
        alignment_subsample_points: int = ALIGNMENT_SUBSAMPLE_POINTS,
        protocol: ProtocolConfig = DEFAULT_PROTOCOL,
        max_retries: int = 2,
        manifest_path: str | Path | None = None,
        bg_backend: str = "rembg",
    ):
        self.dataset_path = Path(dataset_path)
        self.engines = engines
        self.num_samples = num_samples
        self.object_ids = object_ids
        self.manifest_path = Path(manifest_path) if manifest_path is not None else None
        self.bg_backend = bg_backend
        self.num_points = num_points
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.bg_remover = BackgroundRemover(backend=bg_backend)
        self.save_mesh_limit = save_mesh_limit
        self.max_wall_minutes = max_wall_minutes
        # EVAL-13: exposed so the protocol's ICP subsample is configurable.
        self.alignment_subsample_points = int(alignment_subsample_points)
        self.protocol = protocol
        # EVAL-23: how many times a sample may fail before resume stops
        # retrying it. Failed rows carry an error_type and no chamfer_distance,
        # so without a budget they were retried on every run.
        self.max_retries = int(max_retries)
        self._t_runner_start = time.perf_counter()
        self._stop_requested = False
        self._meshes_saved = 0
        self.results: list[dict[str, Any]] = []
        if resume_json_path and Path(resume_json_path).exists():
            try:
                prior = json.loads(Path(resume_json_path).read_text())
                if isinstance(prior, list):
                    self.results = [
                        r
                        for r in prior
                        if isinstance(r, dict)
                        and r.get("chamfer_distance") is not None
                        and not pd.isna(r.get("chamfer_distance"))
                    ]
                    print(
                        f"[BenchmarkRunner] Resumed {len(self.results)} completed rows from {resume_json_path} ✅"
                    )
            except Exception as e:
                print(f"[BenchmarkRunner] Resume load warning: {e}")

    @staticmethod
    @lru_cache(maxsize=64)
    def _render_gt_novel(
        mesh_path: Path,
        azimuth_deg: float = 65.0,
        elevation_deg: float = 15.0,
        resolution: int = 256,
    ) -> np.ndarray | None:
        """Render a GT novel view, cached across engines (EVAL-17).

        The runner loops over four engines per sample, so the same GT mesh was
        loaded and rendered four times. ``lru_cache`` keys on the arguments; the
        returned array is treated as read-only by callers.
        """
        return render_gso_mesh_view(
            mesh_path,
            azimuth_deg=azimuth_deg,
            elevation_deg=elevation_deg,
            resolution=resolution,
            return_rgba=False,
        )

    def run(self) -> pd.DataFrame:
        samples = load_gso_samples(
            self.dataset_path,
            num_samples=self.num_samples,
            num_gt_points=self.num_points,
            object_ids=self.object_ids,
            manifest_path=self.manifest_path,
        )
        if not samples:
            raise RuntimeError(f"No valid GSO samples found in {self.dataset_path}")

        # EVAL-27: signal.signal() mutates process-wide state. Save whatever the
        # host had installed and put it back when run() returns, so embedding the
        # runner does not silently change Ctrl-C / SIGTERM behaviour for the
        # calling process.
        def _sig_handler(signum, _frame):
            print(
                f"\n[BenchmarkRunner] Caught signal {signum} — stopping gracefully after current step so outputs are saved!"
            )
            self._stop_requested = True

        _previous_handlers: dict[int, object] = {}
        try:
            for sig in (signal.SIGTERM, signal.SIGINT):
                _previous_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _sig_handler)
        except (ValueError, OSError):
            # signal.signal only works on the main thread. A runner embedded in a
            # worker thread simply runs without the graceful-stop handler — and
            # anything already installed above is restored below, not leaked.
            pass

        try:
            return self._run_engines(samples)
        finally:
            for sig, previous in _previous_handlers.items():
                # signal.getsignal returns None when no handler was installed;
                # signal.signal would reject that, so skip it.
                if previous is None:
                    continue
                try:
                    signal.signal(sig, previous)
                except (ValueError, OSError, TypeError):
                    pass

    def _run_engines(self, samples: list) -> pd.DataFrame:
        """Run every engine over ``samples``. Split out of run() for EVAL-27."""
        for engine in self.engines:
            info = engine.get_engine_info()
            engine_name = info.get("name", engine.__class__.__name__)
            done_ids = {
                r.get("sample_id")
                for r in self.results
                if r.get("engine") == engine_name
                and r.get("chamfer_distance") is not None
                and not pd.isna(r.get("chamfer_distance"))
            }
            # EVAL-23: a failed row has no chamfer_distance, so the filter above
            # never counted it and the sample was retried on every resume — a
            # permanently failing object blocked completion forever. Count the
            # recorded attempts and stop retrying once the budget is spent.
            failed_attempts: dict[str, int] = {}
            for r in self.results:
                if r.get("engine") == engine_name and r.get("error_type"):
                    sid = r.get("sample_id")
                    failed_attempts[sid] = failed_attempts.get(sid, 0) + 1
            given_up = {sid for sid, n in failed_attempts.items() if n >= self.max_retries}
            if given_up:
                print(
                    f"  [{engine_name}] {len(given_up)} sample(s) hit the "
                    f"max_retries={self.max_retries} budget and will not be retried."
                )
            print(
                f"\n{'=' * 60}\n  Evaluating: {engine_name} (already completed: {len(done_ids)}/{len(samples)})\n{'=' * 60}"
            )
            self._meshes_saved = 0
            if len(done_ids) >= len(samples):
                print(f"  [{engine_name}] All {len(samples)} samples already completed! Skipping.")
                continue
            if getattr(engine, "model", None) is None and getattr(engine, "pipeline", None) is None:
                engine.load_model()

            for idx, sample in enumerate(samples):
                if self._stop_requested:
                    print(
                        f"  [{engine_name}] Graceful stop requested at ({idx + 1}/{len(samples)}). Flushing results..."
                    )
                    break
                if self.max_wall_minutes is not None:
                    elapsed_min = (time.perf_counter() - self._t_runner_start) / 60.0
                    if elapsed_min >= self.max_wall_minutes:
                        print(
                            f"  [{engine_name}] Reached max_wall_minutes={self.max_wall_minutes:.1f}m (elapsed={elapsed_min:.1f}m) at ({idx + 1}/{len(samples)}). Stopping cleanly!"
                        )
                        break
                if sample.sample_id in done_ids:
                    print(
                        f"  [{engine_name}] ({idx + 1}/{len(samples)}) {sample.sample_id} -> CACHED (CD={next(r['chamfer_distance'] for r in self.results if r.get('engine') == engine_name and r.get('sample_id') == sample.sample_id):.4f}) ✅"
                    )
                    continue
                if sample.sample_id in given_up:
                    print(
                        f"  [{engine_name}] ({idx + 1}/{len(samples)}) {sample.sample_id} -> SKIPPED (failed {failed_attempts[sample.sample_id]}x, max_retries={self.max_retries})"
                    )
                    continue
                print(
                    f"  [{engine_name}] ({idx + 1}/{len(samples)}) {sample.sample_id} ...",
                    end=" ",
                    flush=True,
                )
                try:
                    raw_img = Image.open(sample.image_path).convert("RGBA")
                    # EVAL-19: record preprocessing and engine latency separately;
                    # keep latency_s as engine-only inference time for compatibility.
                    t_pre = time.perf_counter()
                    clean_img = self.bg_remover.remove(raw_img)
                    preprocess_s = time.perf_counter() - t_pre

                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()

                    t_start = time.perf_counter()
                    recon: ReconstructionResult = engine.predict(clean_img)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    latency = time.perf_counter() - t_start
                    total_s = preprocess_s + latency

                    vram_gb = (
                        torch.cuda.max_memory_allocated() / (1024**3)
                        if torch.cuda.is_available()
                        else 0.0
                    )
                    # EVAL-18: max_memory_allocated excludes the CUDA context,
                    # allocator fragmentation and other processes, so it reads
                    # lower than nvidia-smi. Report it alongside the reserved
                    # figure rather than replacing it, so published numbers do
                    # not move.
                    vram_reserved_gb = (
                        torch.cuda.max_memory_reserved() / (1024**3)
                        if torch.cuda.is_available()
                        else 0.0
                    )

                    row: dict[str, Any] = {
                        "engine": engine_name,
                        "sample_id": sample.sample_id,
                        "latency_s": round(latency, 4),
                        "preprocess_latency_s": round(preprocess_s, 4),
                        "total_latency_s": round(total_s, 4),
                        "vram_peak_gb": round(vram_gb, 2),
                        "vram_reserved_gb": round(vram_reserved_gb, 2),
                    }
                    _regime = getattr(sample, "regime", None)
                    if _regime is not None:
                        row["regime"] = _regime

                    aligned_for_render: Mesh3D | None = None
                    if recon.mesh is not None and sample.gt_points is not None:
                        aligned_for_render, pred_pts = align_mesh_to_gt(
                            recon.mesh,
                            sample.gt_points,
                            num_points=self.num_points,
                            gt_colors=sample.gt_colors,
                            subsample_points=self.alignment_subsample_points,
                            protocol=self.protocol,
                        )
                        row["chamfer_distance"] = compute_chamfer_distance(
                            pred_pts, sample.gt_points
                        )
                        f_scores = compute_f_score(pred_pts, sample.gt_points)
                        row.update(f_scores)
                    else:
                        row["chamfer_distance"] = np.nan
                        row["f_score_0.1"] = np.nan
                        row["f_score_0.2"] = np.nan
                        row["f_score_0.5"] = np.nan

                    # EVAL-22: when alignment fails (or GT points are missing)
                    # we fall back to the engine's raw mesh. Exporting it under
                    # the same name as an aligned mesh made downloads look
                    # comparable across engines when they are not.
                    alignment_failed = aligned_for_render is None
                    row["alignment_failed"] = alignment_failed
                    render_target = (
                        aligned_for_render if aligned_for_render is not None else recon.mesh
                    )
                    if render_target is not None:
                        pred_render_hi = render_novel_view_same_bg(
                            render_target,
                            azimuth_deg=65.0,
                            elevation_deg=15.0,
                            resolution=512,
                            white_bg=True,
                            already_normalized=(aligned_for_render is not None),
                            single_gamma=self.protocol.single_gamma,
                        )
                        gt_render_hi = None
                        if sample.gt_mesh_path and sample.gt_mesh_path.exists():
                            gt_render_hi = self._render_gt_novel(
                                sample.gt_mesh_path,
                                azimuth_deg=65.0,
                                elevation_deg=15.0,
                                resolution=512,
                            )
                        if gt_render_hi is None and sample.gt_novel_Views:
                            gt_img = (
                                Image.open(sample.gt_novel_Views[0])
                                .convert("RGB")
                                .resize((512, 512), Image.LANCZOS)
                            )
                            gt_render_hi = np.array(gt_img)

                        pred_render = (
                            np.array(
                                Image.fromarray(pred_render_hi).resize((256, 256), Image.LANCZOS)
                            )
                            if pred_render_hi is not None
                            else None
                        )
                        gt_render = (
                            np.array(
                                Image.fromarray(gt_render_hi).resize((256, 256), Image.LANCZOS)
                            )
                            if gt_render_hi is not None
                            else None
                        )

                        if (
                            not self.protocol.geometry_only
                            and pred_render is not None
                            and gt_render is not None
                        ):
                            row["psnr"] = compute_psnr(pred_render, gt_render)
                            row["lpips"] = compute_lpips(pred_render, gt_render)
                            row["ssim"] = compute_ssim(pred_render, gt_render)
                        else:
                            row["psnr"] = np.nan
                            row["lpips"] = np.nan
                            row["ssim"] = np.nan

                        if (
                            not self.protocol.geometry_only
                            and self.protocol.include_input_view_metrics
                            and sample.gt_mesh_path
                            and sample.gt_mesh_path.exists()
                        ):
                            pred_in_hi = render_novel_view_same_bg(
                                render_target,
                                azimuth_deg=20.0,
                                elevation_deg=15.0,
                                resolution=512,
                                white_bg=True,
                                already_normalized=(aligned_for_render is not None),
                                single_gamma=self.protocol.single_gamma,
                            )
                            gt_in_hi = self._render_gt_novel(
                                sample.gt_mesh_path,
                                azimuth_deg=20.0,
                                elevation_deg=15.0,
                                resolution=512,
                            )
                            if pred_in_hi is not None and gt_in_hi is not None:
                                pred_in = np.array(
                                    Image.fromarray(pred_in_hi).resize((256, 256), Image.LANCZOS)
                                )
                                gt_in = np.array(
                                    Image.fromarray(gt_in_hi).resize((256, 256), Image.LANCZOS)
                                )
                                row["psnr_input_view"] = compute_psnr(pred_in, gt_in)
                                row["lpips_input_view"] = compute_lpips(pred_in, gt_in)
                                row["ssim_input_view"] = compute_ssim(pred_in, gt_in)

                        if pred_render_hi is not None:
                            qdir = self.output_dir / "qualitative" / sample.sample_id
                            qdir.mkdir(parents=True, exist_ok=True)
                            Image.fromarray(pred_render_hi).save(qdir / f"{engine_name}_novel.png")
                            # EVAL-21: overwrite gt_novel.png and input.png on each run
                            # instead of writing only if absent. This prevents stale
                            # qualitative artefacts from mixing with a new renderer.
                            if gt_render_hi is not None:
                                Image.fromarray(gt_render_hi).save(qdir / "gt_novel.png")
                            _bg_w = Image.new("RGBA", clean_img.size, (255, 255, 255, 255))
                            Image.alpha_composite(_bg_w, clean_img.convert("RGBA")).convert(
                                "RGB"
                            ).save(qdir / "input.png")
                        # Mesh export is independent of render success: a PSNR render
                        # failure must not cost us the geometry. Counter-based so that
                        # resumed/cached rows cannot starve fresh ones (the old idx gate
                        # silently produced 0 meshes when the first N rows were cached).
                        if self._meshes_saved < self.save_mesh_limit:
                            qdir = self.output_dir / "qualitative" / sample.sample_id
                            qdir.mkdir(parents=True, exist_ok=True)
                            try:
                                import trimesh as _tm

                                vc_out = None
                                if render_target.vertex_colors is not None:
                                    vc = np.asarray(render_target.vertex_colors, dtype=np.float32)
                                    vc_out = (np.clip(vc, 0.0, 1.0) * 255.0).astype(np.uint8)
                                _tm.Trimesh(
                                    vertices=render_target.vertices,
                                    faces=render_target.faces,
                                    vertex_colors=vc_out,
                                    process=False,
                                ).export(
                                    str(
                                        qdir
                                        / (
                                            f"{engine_name}_unaligned_mesh.obj"
                                            if alignment_failed
                                            else f"{engine_name}_mesh.obj"
                                        )
                                    )
                                )
                                self._meshes_saved += 1
                            except Exception:
                                pass
                    else:
                        row["psnr"] = np.nan
                        row["lpips"] = np.nan
                        # no render target at all (neither aligned nor raw mesh)
                        row["alignment_failed"] = True

                    # DATA-05: serialise as JSON, not str(dict). The CSV
                    # previously held single-quoted Python reprs that consumers
                    # could not json.loads.
                    row["metadata"] = (
                        json.dumps(recon.metadata, default=str)
                        if recon.metadata is not None
                        else None
                    )
                    self.results.append(row)
                    try:
                        _ck_p = self.output_dir / f"{engine_name.lower()}_results.json"
                        _ck_p.write_text(json.dumps(self.results, indent=2, default=str))
                    except Exception:
                        pass
                    print(
                        f"CD={row['chamfer_distance']:.4f}  "
                        f"F@0.2={row.get('f_score_0.2', float('nan')):.3f}  "
                        f"PSNR={row['psnr']:.2f}dB  "
                        f"t={total_s:.2f}s (pre={preprocess_s:.2f}s, inf={latency:.2f}s)  VRAM={vram_gb:.2f}GB"
                    )
                except Exception as e:
                    # EVAL-24: str(e) alone makes a 400-row run hard to diagnose.
                    # Keep the exception type and log the full traceback.
                    err_type = type(e).__name__
                    tb = traceback.format_exc()
                    print(f"FAILED: {err_type}: {e}")
                    print(tb)
                    err_row = {
                        "engine": engine_name,
                        "sample_id": sample.sample_id,
                        "error": str(e),
                        "error_type": err_type,
                        "traceback": tb,
                    }
                    _regime = getattr(sample, "regime", None)
                    if _regime is not None:
                        err_row["regime"] = _regime
                    self.results.append(err_row)

            try:
                self.save_results(f"{engine_name.lower()}_results.json")
            except Exception as e:
                # EVAL-25: log and surface save errors instead of silently swallowing
                # them. A full disk/permission error must not be silent.
                print(f"[BenchmarkRunner] WARNING: failed to save intermediate results: {e}")
                # Re-raise if it's a critical filesystem error (e.g. no space)
                if isinstance(e, (OSError, IOError)) and (
                    getattr(e, "errno", None) in (28, 13)  # ENOSPC, EACCES
                    or "no space" in str(e).lower()
                    or "permission" in str(e).lower()
                ):
                    raise

            if hasattr(engine, "unload_model"):
                engine.unload_model()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()

        return self.get_results_df()

    def get_results_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.results)

    # EVAL-28: downstream scripts assume these columns exist. A row missing one
    # silently produces a DataFrame without it, so validate before returning.
    REQUIRED_ROW_COLUMNS = (
        "engine",
        "sample_id",
        "latency_s",
        "vram_peak_gb",
        "vram_reserved_gb",
        "chamfer_distance",
        "f_score_0.1",
        "f_score_0.2",
        "f_score_0.5",
        "psnr",
        "lpips",
    )
    # A failed row carries only these keys; anything else is a success row.
    ERROR_ROW_COLUMNS = ("engine", "sample_id", "error")

    def validate_results(self) -> None:
        """Raise if any result row does not match the expected schema."""
        for i, row in enumerate(self.results):
            keys = set(row)
            if "error" in keys:
                missing = set(self.ERROR_ROW_COLUMNS) - keys
                if missing:
                    raise ValueError(f"result row {i} (error) missing columns: {sorted(missing)}")
                continue
            missing = set(self.REQUIRED_ROW_COLUMNS) - keys
            if missing:
                raise ValueError(f"result row {i} missing columns: {sorted(missing)}")

    def get_summary_df(self) -> pd.DataFrame:
        df = self.get_results_df()
        if df.empty:
            return df
        # EVAL-26: rows that only carry engine/sample_id/error are failures, not
        # evaluations. Including them made the row count misleading (means skip
        # NaNs, but n was inflated). Separate them and report both counts.
        error_rows = df[df["error"].notna()] if "error" in df.columns else df.iloc[0:0]
        ok_rows = df[df["error"].isna()] if "error" in df.columns else df
        numeric_cols = [
            "latency_s",
            "preprocess_latency_s",
            "total_latency_s",
            "vram_peak_gb",
            "vram_reserved_gb",
            "chamfer_distance",
            "f_score_0.1",
            "f_score_0.2",
            "f_score_0.5",
            "psnr",
            "lpips",
        ]
        existing = [c for c in numeric_cols if c in ok_rows.columns]
        if not existing:
            return pd.DataFrame()
        summary = ok_rows.groupby("engine")[existing].agg(["mean", "std"]).round(4)
        # Record how many rows fed each engine's means, and how many failed.
        counts = ok_rows.groupby("engine").size().rename("n_success")
        summary.insert(0, "n_success", counts)
        if not error_rows.empty:
            n_fail = error_rows.groupby("engine").size().rename("n_failed")
            summary = summary.join(n_fail)
            summary["n_failed"] = summary["n_failed"].fillna(0).astype(int)
        return summary

    def save_results(self, filename: str = "benchmark_results.json") -> Path:
        # EVAL-28: validate the schema before writing so a malformed row fails
        # loudly here rather than in a downstream script.
        self.validate_results()
        out_path = Path(filename) if Path(filename).is_absolute() else (self.output_dir / filename)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(self.results, f, indent=2, default=str)
        print(f"[BenchmarkRunner] Results saved to {out_path}")
        return out_path
