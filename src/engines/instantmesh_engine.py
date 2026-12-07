"""InstantMesh Engine — Zero123++ + FlexiCubes LRM wrapper (arXiv:2404.07191)."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from ._memory import free_cuda_cache
from ._outputs import prepare_rgba_and_white_rgb
from ._paths import extend_sys_path
from .base import AbstractEngine, Mesh3D, ReconstructionResult


def _extract_instantmesh_payload(mesh_out: Any) -> Mesh3D:
    """Normalize InstantMesh extract_mesh() vertex/face/color arrays into Mesh3D."""
    if isinstance(mesh_out, tuple) and len(mesh_out) >= 3:
        verts, faces, colors = mesh_out[0], mesh_out[1], mesh_out[2]
    elif isinstance(mesh_out, tuple) and len(mesh_out) == 2:
        verts, faces, colors = mesh_out[0], mesh_out[1], None
    else:
        verts = mesh_out.vertices
        faces = mesh_out.faces
        vis = getattr(mesh_out, "visual", None)
        colors = getattr(vis, "vertex_colors", None) if vis is not None else None

    v_np = np.ascontiguousarray(np.asarray(verts, dtype=np.float32))
    f_np = np.ascontiguousarray(np.asarray(faces, dtype=np.int64))
    vc_np = None
    if colors is not None:
        arr = np.asarray(colors, dtype=np.float32)[:, :3]
        if len(arr) and float(arr.max()) > 1.5:
            arr = arr / 255.0
        if len(arr) == len(v_np):
            vc_np = np.ascontiguousarray(np.clip(arr, 0.0, 1.0), dtype=np.float32)

    mesh = Mesh3D(vertices=v_np, faces=f_np, vertex_colors=vc_np)
    mesh.validate()
    return mesh


class InstantMeshEngine(AbstractEngine):
    """Sparse-view LRM + FlexiCubes wrapper with CPU–GPU stage offloading for T4."""

    def __init__(
        self,
        device: str = "cuda",
        repo_dir: str | Path | None = None,
        config_path: str = "configs/instant-mesh-large.yaml",
        diffusion_steps: int = 75,
        seed: int = 42,
        staged_offload: bool = True,
    ):
        self.device = device
        self.repo_dir = Path(repo_dir) if repo_dir is not None else None
        self.config_path = config_path
        self.diffusion_steps = int(diffusion_steps)
        self.seed = int(seed)
        self.staged_offload = bool(staged_offload)
        self._mv_pipe: Any = None
        self._lrm_model: Any = None
        self._input_cameras: Any = None
        self._repo_root: Path | None = None
        self.dev: torch.device | None = None

    def load_model(self) -> None:
        if self._mv_pipe is not None and self._lrm_model is not None:
            return
        candidates = [
            *([] if self.repo_dir is None else [self.repo_dir]),
            Path("/tmp/InstantMesh"),
            Path.cwd() / "engines" / "InstantMesh",
        ]
        extend_sys_path(*candidates)
        for c in candidates:
            if c.is_dir():
                self._repo_root = c
                break
        if self._repo_root is not None:
            import src as _benchmark_src

            upstream_src = str(self._repo_root / "src")
            if (self._repo_root / "src").is_dir() and upstream_src not in _benchmark_src.__path__:
                _benchmark_src.__path__.append(upstream_src)

        from diffusers import DiffusionPipeline, EulerAncestralDiscreteScheduler
        from huggingface_hub import hf_hub_download
        from omegaconf import OmegaConf

        from src.utils.camera_util import get_zero123plus_input_cameras
        from src.utils.infer_util import instantiate_from_config

        self.dev = torch.device(self.device if torch.cuda.is_available() else "cpu")
        cfg_file = Path(self.config_path)
        if not cfg_file.is_absolute() and self._repo_root is not None:
            cfg_file = self._repo_root / self.config_path
        config = OmegaConf.load(str(cfg_file))
        model_cfg = config.model_config

        mv_pipe = DiffusionPipeline.from_pretrained(
            "sudo-ai/zero123plus-v1.2",
            custom_pipeline="zero123plus",
            torch_dtype=torch.float16 if self.dev.type == "cuda" else torch.float32,
        )
        mv_pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(
            mv_pipe.scheduler.config, timestep_spacing="trailing"
        )
        unet_ckpt = hf_hub_download(
            repo_id="TencentARC/InstantMesh",
            filename="diffusion_pytorch_model.bin",
            repo_type="model",
        )
        state = torch.load(unet_ckpt, map_location="cpu", weights_only=True)
        mv_pipe.unet.load_state_dict(state, strict=True)

        lrm = instantiate_from_config(model_cfg)
        lrm_ckpt = hf_hub_download(
            repo_id="TencentARC/InstantMesh",
            filename=f"{Path(self.config_path).stem.replace('-', '_')}.ckpt",
            repo_type="model",
        )
        lrm_sd = torch.load(lrm_ckpt, map_location="cpu", weights_only=True)
        if "state_dict" in lrm_sd:
            lrm_sd = {
                k[14:]: v for k, v in lrm_sd["state_dict"].items() if k.startswith("lrm_generator.")
            }
        lrm.load_state_dict(lrm_sd, strict=True)
        lrm.eval()
        if hasattr(lrm, "init_flexicubes_geometry"):
            lrm.init_flexicubes_geometry(self.dev, fovy=30.0)

        self._mv_pipe = mv_pipe.to("cpu" if self.staged_offload else self.dev)
        self._lrm_model = lrm.to("cpu" if self.staged_offload else self.dev)
        self._input_cameras = get_zero123plus_input_cameras(batch_size=1, radius=4.0).to(self.dev)

    @torch.no_grad()
    def predict(self, image: Image.Image) -> ReconstructionResult:
        if self._mv_pipe is None or self._lrm_model is None:
            self.load_model()

        t0 = time.perf_counter()
        from einops import rearrange
        from torchvision.transforms import v2

        rgba, _rgb = prepare_rgba_and_white_rgb(image)
        if self.staged_offload:
            self._mv_pipe.to(self.dev)
        try:
            gen = torch.Generator(device=self.dev).manual_seed(self.seed)
            mv_img = self._mv_pipe(
                rgba, num_inference_steps=self.diffusion_steps, generator=gen
            ).images[0]
        finally:
            if self.staged_offload:
                self._mv_pipe.to("cpu")
                gc.collect()
                free_cuda_cache()

        imgs = v2.functional.to_tensor(mv_img).unsqueeze(0).to(self.dev)
        imgs = rearrange(imgs, "b c (n h) (m w) -> b (n m) c h w", n=3, m=2)
        if self.staged_offload:
            self._lrm_model.to(self.dev)
        try:
            planes = self._lrm_model.forward_planes(imgs, self._input_cameras)
            mesh_out = self._lrm_model.extract_mesh(planes, use_texture_map=False)
        finally:
            if self.staged_offload:
                self._lrm_model.to("cpu")
                gc.collect()
                free_cuda_cache()

        mesh = _extract_instantmesh_payload(mesh_out)
        elapsed = time.perf_counter() - t0
        return ReconstructionResult(
            mesh=mesh,
            metadata={
                "engine": "InstantMesh",
                "track": "textured",
                "latency_s": round(elapsed, 4),
                "vertex_count": int(len(mesh.vertices)),
                "face_count": int(len(mesh.faces)),
                "has_vertex_colors": mesh.vertex_colors is not None,
            },
        )

    def get_engine_info(self) -> dict[str, Any]:
        return {
            "name": "InstantMesh",
            "arxiv_id": "2404.07191",
            "track": "textured",
            "representation": "Sparse-view LRM + FlexiCubes",
            "turing_backend": "sdpa",
            "staged_offload": self.staged_offload,
            "config_path": self.config_path,
        }

    def unload_model(self) -> None:
        self._mv_pipe = None
        self._lrm_model = None
        self._input_cameras = None
        gc.collect()
        free_cuda_cache()
        super().unload_model()
