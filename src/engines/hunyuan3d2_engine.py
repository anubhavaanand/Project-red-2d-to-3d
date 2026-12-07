"""Hunyuan3D-2 Engine — shape DiT + staged Paint wrapper (arXiv:2501.12202)."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from ._memory import free_cuda_cache
from ._outputs import mesh3d_from_trimesh, prepare_rgba_and_white_rgb
from ._paths import extend_sys_path
from .base import AbstractEngine, ReconstructionResult


class Hunyuan3D2Engine(AbstractEngine):
    """Wrapper supporting both shape-only (`geometry_only`) and staged Paint (`textured`) tracks."""

    def __init__(
        self,
        device: str = "cuda",
        repo_dir: str | Path | None = None,
        model_id: str = "tencent/Hunyuan3D-2",
        subfolder: str = "hunyuan3d-dit-v2-0",
        with_texture: bool = False,
        staged_offload: bool = True,
        num_inference_steps: int = 30,
        octree_resolution: int = 256,
        seed: int = 42,
    ):
        self.device = device
        self.repo_dir = Path(repo_dir) if repo_dir is not None else None
        self.model_id = model_id
        self.subfolder = subfolder
        self.with_texture = bool(with_texture)
        self.staged_offload = bool(staged_offload)
        self.num_inference_steps = int(num_inference_steps)
        self.octree_resolution = int(octree_resolution)
        self.seed = int(seed)
        self._shape_pipe: Any = None
        self._paint_pipe: Any = None
        self.dev: torch.device | None = None

    def load_model(self) -> None:
        if self._shape_pipe is not None:
            return
        candidates = [
            *([] if self.repo_dir is None else [self.repo_dir]),
            Path("/tmp/Hunyuan3D-2"),
            Path.cwd() / "engines" / "Hunyuan3D-2",
        ]
        extend_sys_path(*candidates)

        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

        self.dev = torch.device(self.device if torch.cuda.is_available() else "cpu")
        self._shape_pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            self.model_id,
            subfolder=self.subfolder,
        )
        if not self.staged_offload:
            self._shape_pipe.to(self.dev)
        else:
            # Keep initial residency on CPU; stage onto CUDA only during predict().
            self._shape_pipe.to("cpu")

        if self.with_texture:
            from hy3dgen.texgen import Hunyuan3DPaintPipeline

            self._paint_pipe = Hunyuan3DPaintPipeline.from_pretrained(self.model_id)
            if not self.staged_offload:
                self._paint_pipe.to(self.dev)
            else:
                self._paint_pipe.to("cpu")

    def _run_shape_stage(self, rgba: Image.Image) -> Any:
        if self.staged_offload:
            self._shape_pipe.to(self.dev)
        try:
            gen = torch.Generator(device=self.dev).manual_seed(self.seed)
            out = self._shape_pipe(
                image=rgba,
                num_inference_steps=self.num_inference_steps,
                octree_resolution=self.octree_resolution,
                generator=gen,
            )
            return out[0] if isinstance(out, (list, tuple)) else out
        finally:
            if self.staged_offload:
                self._shape_pipe.to("cpu")
                gc.collect()
                free_cuda_cache()

    def _run_paint_stage(self, raw_mesh: Any, rgba: Image.Image) -> Any:
        if self.staged_offload:
            self._paint_pipe.to(self.dev)
        try:
            return self._paint_pipe(raw_mesh, image=rgba)
        finally:
            if self.staged_offload:
                self._paint_pipe.to("cpu")
                gc.collect()
                free_cuda_cache()

    @torch.no_grad()
    def predict(self, image: Image.Image) -> ReconstructionResult:
        if self._shape_pipe is None:
            self.load_model()

        t0 = time.perf_counter()
        rgba, _rgb = prepare_rgba_and_white_rgb(image)
        raw_mesh = self._run_shape_stage(rgba)
        if self.with_texture and self._paint_pipe is not None:
            raw_mesh = self._run_paint_stage(raw_mesh, rgba)

        mesh = mesh3d_from_trimesh(
            raw_mesh,
            engine=self.get_engine_info()["name"],
            include_appearance=self.with_texture,
        )
        elapsed = time.perf_counter() - t0
        info = self.get_engine_info()
        return ReconstructionResult(
            mesh=mesh,
            metadata={
                "engine": info["name"],
                "track": info["track"],
                "latency_s": round(elapsed, 4),
                "vertex_count": int(len(mesh.vertices)),
                "face_count": int(len(mesh.faces)),
                "has_uv_texture": mesh.texture_map is not None,
                "staged_offload": self.staged_offload,
            },
        )

    def get_engine_info(self) -> dict[str, Any]:
        track = "textured" if self.with_texture else "geometry_only"
        name = "Hunyuan3D-2.0" if self.with_texture else "Hunyuan3D-2.0-Shape"
        return {
            "name": name,
            "arxiv_id": "2501.12202",
            "track": track,
            "representation": "Shape DiT + PBR Paint" if self.with_texture else "Flow Shape DiT",
            "turing_backend": "sdpa",
            "staged_offload": self.staged_offload,
            "model_id": self.model_id,
        }

    def unload_model(self) -> None:
        self._shape_pipe = None
        self._paint_pipe = None
        gc.collect()
        free_cuda_cache()
        super().unload_model()
