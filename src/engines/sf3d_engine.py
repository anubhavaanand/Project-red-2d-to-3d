"""
SF3D Engine — Stable Fast 3D (Stability AI, arXiv:2408.00653) wrapper.

Model:  stabilityai/stable-fast-3d (HuggingFace, non-commercial community license)
Arch:   DINOv2 + LRM-style transformer → DMTet mesh extraction (vs TripoSR's
        Marching Cubes) → spherical-Gaussian delighting → UV unwrap (xatlas)
VRAM:   ~6–7 GB default (fits T4 15 GB comfortably)
Speed:  ~0.5 s on A100; measured ~1.5–2 s expected on T4
Role in benchmark: 4th engine, Paradigm-1 ablation (DMTet vs Marching Cubes)

Requires (install order matters, same JIT-build family as spconv):
    git clone https://github.com/Stability-AI/stable-fast-3d
    pip install -r stable-fast-3d/requirements.txt
    cd stable-fast-3d/custom_rasterizer && python setup.py install
    cd ../texture && python setup.py install
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from ._mask import FILTER_SPECKLE, alpha_is_usable, derive_foreground_mask
from ._memory import free_cuda_cache
from ._outputs import extract_mesh_object
from ._paths import extend_sys_path
from .base import AbstractEngine, Mesh3D, ReconstructionResult


def _summarize_glob_dict(glob_dict) -> dict:
    """Reduce run_image's second return value to JSON-safe provenance.

    ENG-40: the value was unpacked and never used. It may contain tensors or
    other non-serialisable objects, so keep only scalars and short strings.
    """
    if not isinstance(glob_dict, dict):
        return {}

    summary: dict = {}
    for key, value in glob_dict.items():
        if isinstance(value, (int, float, str, bool)) or value is None:
            summary[str(key)] = value
        elif isinstance(value, (list, tuple)) and len(value) <= 8:
            summary[str(key)] = [v for v in value if isinstance(v, (int, float, str, bool))]
    return summary


class SF3DEngine(AbstractEngine):
    """Thin wrapper around the official SF3D pipeline."""

    def __init__(
        self,
        device: str = "cuda",
        texture_resolution: int = 1024,
        low_vram_mode: bool = True,
    ):
        self.device = device
        self.texture_resolution = texture_resolution
        # ENG-37: low_vram_mode was hardcoded True at the call site, so hosts
        # with more VRAM could not disable the delighting offload.
        self.low_vram_mode = low_vram_mode
        self.model = None
        self._sf3d_dir: Path | None = None

    def _locate_repo(self) -> Path:
        """Find the stable-fast-3d checkout (workspace root or alongside src/)."""
        candidates = [
            Path(__file__).resolve().parents[2] / "stable-fast-3d",
            Path(__file__).resolve().parents[3] / "stable-fast-3d",
            Path("/kaggle/working/stable-fast-3d"),
        ]
        for c in candidates:
            if (c / "sf3d").is_dir():
                return c
        raise RuntimeError(
            "stable-fast-3d repo not found. Clone it and build custom_rasterizer "
            "+ texture extensions first (see module docstring)."
        )

    def load_model(self) -> None:
        try:
            self._sf3d_dir = self._locate_repo()
            # SEC-16: append (never prepend) so a planted module in a
            # world-writable clone dir cannot shadow a real dependency.
            extend_sys_path(self._sf3d_dir)
            from sf3d.system import SF3D  # official loader

            self.model = SF3D.from_pretrained(
                "stabilityai/stable-fast-3d",
                config_name="sf3d.yaml",
                low_vram_mode=self.low_vram_mode,  # ENG-37: configurable; default True is T4-safe
            )
            self.model.to(self.device).eval()
        except Exception as e:
            raise RuntimeError(f"SF3D load failed: {e}") from e

    @torch.no_grad()
    def predict(self, image: Image.Image) -> ReconstructionResult:
        if self.model is None:
            self.load_model()

        # Issue #399: apply shared foreground mask fallback on opaque images,
        # matching TripoSR/LGM/TRELLIS/SPAR3D instead of passing alpha=255 everywhere.
        rgba = image.convert("RGBA")
        arr = np.array(rgba)
        if not alpha_is_usable(arr):
            fg = derive_foreground_mask(arr, filter_speckle=FILTER_SPECKLE)
            if fg.any():
                arr[..., 3] = fg.astype(np.uint8) * 255
                rgba = Image.fromarray(arr, mode="RGBA")

        t0 = time.perf_counter()
        # ENG-41: torch.cuda.device("cpu") raises. Only enter the CUDA context
        # when the engine actually targets a CUDA device.
        if str(self.device).startswith("cuda"):
            with torch.cuda.device(self.device):
                mesh_out, glob_dict = self.model.run_image(
                    rgba,
                    bake_resolution=self.texture_resolution,
                )
        else:
            mesh_out, glob_dict = self.model.run_image(
                rgba,
                bake_resolution=self.texture_resolution,
            )
        latency = time.perf_counter() - t0

        # ENG-38: mesh_out[0] assumed a sequence; a bare Trimesh would be
        # indexed as a vertex array and fail obscurely. Validate the payload.
        tm = extract_mesh_object(mesh_out, engine="SF3D")  # trimesh.Trimesh with UV

        normal_fix = "already outward"
        try:
            if float(tm.volume) < 0:
                tm.faces = np.ascontiguousarray(tm.faces[:, [0, 2, 1]])
                normal_fix = "inverted (negative volume) -> fixed"
        except Exception as ne:
            normal_fix = f"volume unavailable ({type(ne).__name__})"

        # Extract UV coordinates and texture map from trimesh visual
        uv_coords = None
        texture_map = None
        if hasattr(tm.visual, "uv") and tm.visual.uv is not None:
            uv_coords = np.asarray(tm.visual.uv, dtype=np.float32)
        if hasattr(tm.visual, "material") and tm.visual.material is not None:
            mat = tm.visual.material
            tex = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
            if tex is not None:
                texture_map = tex.copy() if hasattr(tex, "copy") else tex

        mesh = Mesh3D(
            vertices=np.asarray(tm.vertices, dtype=np.float32),
            faces=np.asarray(tm.faces, dtype=np.int32),
            uv_coords=uv_coords,
            texture_map=texture_map,
        )
        # ENG-42: validate at the source rather than in export/rendering.
        mesh.validate()
        metadata: dict[str, Any] = {
            "engine": "SF3D",
            "latency_s": round(latency, 3),
            "vertex_count": len(mesh.vertices),
            "face_count": len(mesh.faces),
            "texture_resolution": self.texture_resolution,
            "normal_fix": normal_fix,
            "note": "DMTet extraction + UV unwrap (vs TripoSR Marching Cubes)",
            # ENG-40: run_image's second return value was assigned and dropped.
            # Keep the scalar entries that are cheap and useful for provenance.
            "glob_dict": _summarize_glob_dict(glob_dict),
        }
        free_cuda_cache()
        return ReconstructionResult(mesh=mesh, metadata=metadata)

    def get_engine_info(self) -> dict[str, Any]:
        return {
            "name": "SF3D",
            "paper": "arXiv:2408.00653",
            "hf_repo": "stabilityai/stable-fast-3d",
            "latency_approx": "~0.5s (A100) / ~1.5-2s (T4 expected)",
            "vram_approx": "~6-7 GB (low_vram_mode=True)",
            "output_formats": ["textured UV mesh (DMTet)"],
            "license": "Stability AI non-commercial community license (research OK, disclose in paper)",
        }
