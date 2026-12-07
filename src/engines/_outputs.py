"""Shared validation and conversion helpers for engine output payloads."""

from __future__ import annotations

import numpy as np
from PIL import Image

from ._mask import alpha_is_usable, derive_foreground_mask
from .base import Mesh3D


class EngineOutputError(RuntimeError):
    """Raised when an engine returns a payload this project cannot read."""


def prepare_rgba_and_white_rgb(image: Image.Image) -> tuple[Image.Image, Image.Image]:
    """Return (clean_rgba, white_composited_rgb) using border-floodfill masking."""
    rgba = image.convert("RGBA")
    arr = np.asarray(rgba)
    if not alpha_is_usable(arr):
        mask = derive_foreground_mask(arr[..., :3], filter_speckle=True)
        arr = arr.copy()
        arr[..., 3] = np.where(mask, 255, 0).astype(np.uint8)
        rgba = Image.fromarray(arr, mode="RGBA")
    white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    rgb = Image.alpha_composite(white, rgba).convert("RGB")
    return rgba, rgb


def _normalize_rgb_array(arr: np.ndarray) -> np.ndarray:
    vc = np.asarray(arr, dtype=np.float32)[:, :3]
    if len(vc) and float(vc.max()) > 1.5:
        vc = vc / 255.0
    return np.ascontiguousarray(np.clip(vc, 0.0, 1.0), dtype=np.float32)


def mesh3d_from_trimesh(
    mesh_out,
    engine: str = "engine",
    *,
    include_appearance: bool = True,
) -> Mesh3D:
    """Convert an upstream Trimesh or sequence payload into a validated Mesh3D."""
    mesh_obj = extract_mesh_object(mesh_out, engine=engine)
    if isinstance(mesh_obj, tuple) and len(mesh_obj) == 2 and not hasattr(mesh_obj, "vertices"):
        verts = np.ascontiguousarray(np.asarray(mesh_obj[0], dtype=np.float32))
        faces = np.ascontiguousarray(np.asarray(mesh_obj[1], dtype=np.int64))
    else:
        verts = np.ascontiguousarray(np.asarray(mesh_obj.vertices, dtype=np.float32))
        faces = np.ascontiguousarray(np.asarray(mesh_obj.faces, dtype=np.int64))

    vertex_colors = None
    uv_coords = None
    texture_map = None

    if include_appearance:
        vis = getattr(mesh_obj, "visual", None)
        if vis is not None:
            uv = getattr(vis, "uv", None)
            mat = getattr(vis, "material", None)
            tex_img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
            if uv is not None and tex_img is not None and len(uv) == len(verts):
                uv_coords = np.ascontiguousarray(np.asarray(uv, dtype=np.float32)[:, :2])
                texture_map = (
                    tex_img
                    if isinstance(tex_img, Image.Image)
                    else Image.fromarray(np.asarray(tex_img))
                ).convert("RGB")
            elif getattr(vis, "vertex_colors", None) is not None and len(vis.vertex_colors) == len(
                verts
            ):
                vertex_colors = _normalize_rgb_array(vis.vertex_colors)

    mesh = Mesh3D(
        vertices=verts,
        faces=faces,
        vertex_colors=vertex_colors,
        uv_coords=uv_coords,
        texture_map=texture_map,
    )
    mesh.validate()
    return mesh


def extract_mesh_object(mesh_out, engine: str = "engine"):
    """Return the mesh object from an engine's ``run_image()`` output.

    ENG-36 / ENG-38: both SPAR3D and SF3D did ``mesh_out[0]`` (or a conditional
    variant) without checking the payload. A bare ``Trimesh`` return was indexed
    as a vertex array, and a dict raised ``KeyError``. Validate instead: accept
    a non-empty list/tuple, or a bare object exposing ``vertices`` and ``faces``.
    """
    if isinstance(mesh_out, (list, tuple)):
        if not mesh_out:
            raise EngineOutputError(f"{engine} returned an empty sequence")
        return mesh_out[0]

    if isinstance(mesh_out, dict):
        raise EngineOutputError(
            f"{engine} returned a dict (keys: {sorted(mesh_out)}); expected a mesh"
        )

    if not hasattr(mesh_out, "vertices") or not hasattr(mesh_out, "faces"):
        raise EngineOutputError(
            f"{engine} returned {type(mesh_out).__name__}, which has no vertices/faces"
        )

    return mesh_out
