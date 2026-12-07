"""TripoSG Engine — audited geometry-only wrapper for VAST-AI-Research/TripoSG (arXiv:2502.06608)."""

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


class TripoSGEngine(AbstractEngine):
    """Geometry-only 1.5B Rectified Flow SDF wrapper compatible with Tesla T4 (sm_75)."""

    def __init__(
        self,
        device: str = "cuda",
        repo_dir: str | Path | None = None,
        model_id: str = "VAST-AI/TripoSG",
        num_inference_steps: int = 50,
        guidance_scale: float = 7.0,
        faces: int = -1,
        seed: int = 42,
    ):
        self.device = device
        self.repo_dir = Path(repo_dir) if repo_dir is not None else None
        self.model_id = model_id
        self.num_inference_steps = int(num_inference_steps)
        self.guidance_scale = float(guidance_scale)
        self.faces = int(faces)
        self.seed = int(seed)
        self._pipe: Any = None
        self.dev: torch.device | None = None

    def load_model(self) -> None:
        if self._pipe is not None:
            return
        from huggingface_hub import snapshot_download

        candidates = [
            *([] if self.repo_dir is None else [self.repo_dir]),
            Path("/tmp/TripoSG"),
            Path.cwd() / "engines" / "TripoSG",
        ]
        if not extend_sys_path(*candidates):
            # Allow pre-installed triposg package on sys.path as well.
            pass

        from triposg.pipelines.pipeline_triposg import TripoSGPipeline

        self.dev = torch.device(self.device if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.dev.type == "cuda" else torch.float32
        local_dir = snapshot_download(repo_id=self.model_id)
        pipe = TripoSGPipeline.from_pretrained(local_dir)
        self._pipe = pipe.to(self.dev, dtype)

    @torch.no_grad()
    def predict(self, image: Image.Image) -> ReconstructionResult:
        if self._pipe is None:
            self.load_model()

        t0 = time.perf_counter()
        _rgba, rgb = prepare_rgba_and_white_rgb(image)
        gen = torch.Generator(device=self.dev).manual_seed(self.seed)

        kwargs: dict[str, Any] = {
            "image": rgb,
            "generator": gen,
            "num_inference_steps": self.num_inference_steps,
            "guidance_scale": self.guidance_scale,
        }
        if self.faces > 0:
            kwargs["faces"] = self.faces

        output = self._pipe(**kwargs)
        payload = next(
            (
                v
                for attr in ("samples", "meshes", "mesh")
                if (v := getattr(output, attr, None)) is not None
            ),
            output,
        )
        mesh = mesh3d_from_trimesh(payload, engine="TripoSG", include_appearance=False)
        elapsed = time.perf_counter() - t0
        return ReconstructionResult(
            mesh=mesh,
            metadata={
                "engine": "TripoSG",
                "track": "geometry_only",
                "latency_s": round(elapsed, 4),
                "vertex_count": int(len(mesh.vertices)),
                "face_count": int(len(mesh.faces)),
                "num_inference_steps": self.num_inference_steps,
                "guidance_scale": self.guidance_scale,
            },
        )

    def get_engine_info(self) -> dict[str, Any]:
        return {
            "name": "TripoSG",
            "arxiv_id": "2502.06608",
            "track": "geometry_only",
            "representation": "Rectified Flow SDF Mesh",
            "turing_backend": "sdpa",
            "model_id": self.model_id,
        }

    def unload_model(self) -> None:
        self._pipe = None
        gc.collect()
        free_cuda_cache()
        super().unload_model()
