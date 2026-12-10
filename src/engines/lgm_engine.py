"""
LGM Engine — audited wrapper for 3DTopia/LGM (ashawkey/LGM).

Fixes applied from repo_2_lgm.txt & repo_1_triposr.txt audit:
1. True RGBA foreground mask for `kiui.op.recenter(image_np, mask, border_ratio=0.2)`.
2. Filters transparent background splats (`opacity > 0.05`) and 1% outliers BEFORE
   computing the 256^3 Marching Cubes bounding box.
3. Uses `skimage.measure.marching_cubes` directly on the CPU density grid so vertex
   axes stay strictly `(x, y, z)` (avoiding `torchmcubes`'s `[2, 1, 0]` mirror flip!).
4. Cleans floating islands via `tm.split(only_watertight=False)` and bakes 3-channel
   RGB colors from k=6 nearest core foreground Gaussians.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from PIL import Image

from ._compat import lgm_xformers_shim
from ._mask import FILTER_SPECKLE, derive_foreground_mask
from ._memory import free_cuda_cache
from ._paths import extend_sys_path
from .base import AbstractEngine, GaussianCloud, Mesh3D, ReconstructionResult

LGM_NEGATIVE_PROMPT = (
    "ugly, blurry, pixelated obscure, unnatural colors, poor lighting, "
    "dull, unclear, cropped, lowres, low quality, artifacts, duplicate"
)


class LgmMeshExtractionError(RuntimeError):
    """ENG-20: raised when LGM cannot turn its Gaussians into a mesh.

    Previously every failure printed a message and returned ``None``, so the
    runner recorded a NaN Chamfer Distance with no structured error.
    """


class LgmViewError(RuntimeError):
    """ENG-14: raised when ImageDream returns an unexpected view payload."""


def reorder_mv_views(mv_image) -> np.ndarray:
    """Reorder ImageDream's views into LGM's input layout.

    ENG-14: ImageDream returns four views as (front, right, back, left),
    sometimes followed by the conditioning input as a 5th entry, either as a
    Python list/tuple or as a 4-D ``np.ndarray`` of shape ``(N, H, W, C)``.
    LGM expects (front, left, back, right), i.e. indices (1, 2, 3, 0). The old
    code indexed ``[1..3]`` and ``[0]`` blind, which raised IndexError or
    silently assigned wrong views if the pipeline ever returned a different
    layout.
    """
    if isinstance(mv_image, np.ndarray):
        valid = mv_image.ndim == 4 and mv_image.shape[0] >= 4
        count = mv_image.shape[0] if mv_image.ndim >= 1 else "0d"
    elif isinstance(mv_image, (list, tuple)):
        valid = len(mv_image) >= 4
        count = len(mv_image)
    else:
        valid = False
        count = len(mv_image) if hasattr(mv_image, "__len__") else "n/a"

    if not valid:
        raise LgmViewError(
            f"ImageDream returned {type(mv_image).__name__} with {count} entries; "
            "expected 4 views (front, right, back, left)"
        )
    return np.stack([np.asarray(mv_image[i]) for i in (1, 2, 3, 0)], axis=0)


def _flatten_gaussians(gaussians_arr: np.ndarray) -> np.ndarray:
    """Normalize LGM ``forward_gaussians`` output to ``(N, 14)`` float32.

    Real ``LGM.forward_gaussians`` returns ``(B, N, 14)`` (3-D), while
    synthetic or alternate feature grids may return ``(B, 14, H, W)`` (4-D).
    """
    g = np.asarray(gaussians_arr, dtype=np.float32)
    if g.ndim == 3:
        if g.shape[-1] != 14:
            raise LgmMeshExtractionError(f"Expected 14 Gaussian channels, got shape {g.shape}")
        return g.reshape(-1, 14)
    if g.ndim == 4:
        if g.shape[1] != 14:
            raise LgmMeshExtractionError(f"Expected 14 Gaussian channels, got shape {g.shape}")
        return g.transpose(0, 2, 3, 1).reshape(-1, 14)
    raise LgmMeshExtractionError(f"Unexpected LGM gaussians shape: {g.shape}")


# ENG-17: opacity thresholds used to build the foreground set, tried in order
# until enough points survive. These are the values the published numbers were
# produced with; they are configurable per engine instance.
DEFAULT_OPACITY_THRESHOLDS = (0.10, 0.08, 0.03)
DEFAULT_MIN_FOREGROUND_POINTS = 200


def _select_foreground(
    opacities: np.ndarray,
    min_points: int = DEFAULT_MIN_FOREGROUND_POINTS,
    thresholds: tuple = DEFAULT_OPACITY_THRESHOLDS,
) -> tuple[np.ndarray, float | None]:
    """Pick the first opacity threshold that leaves enough points.

    Returns ``(mask, threshold_used)`` where ``threshold_used`` is ``None`` when
    the all-points fallback fired, so the caller can record it.
    """
    opacities = np.asarray(opacities, dtype=np.float32).reshape(-1)
    for threshold in thresholds:
        mask = opacities > threshold
        if int(mask.sum()) >= min_points:
            return mask, float(threshold)
    return np.ones_like(opacities, dtype=bool), None


class LGMEngine(AbstractEngine):
    def __init__(
        self,
        device: str = "cuda",
        mv_guidance_scale: float = 5.0,
        mv_num_inference_steps: int = 30,
        elevation: float = 0.0,
        big: bool = True,
        opacity_thresholds: tuple = DEFAULT_OPACITY_THRESHOLDS,
        min_foreground_points: int = DEFAULT_MIN_FOREGROUND_POINTS,
        iso_percentile: float = 48.0,
        fixed_iso_level: float | None = None,
        mesh_method: Literal["proxy_mc", "convert_nerf_uv"] = "proxy_mc",
    ):
        self.device = device
        self.mv_guidance_scale = mv_guidance_scale
        self.mv_num_inference_steps = mv_num_inference_steps
        self.elevation = elevation
        # ENG-43: `big` moved here so load_model() matches the abstract
        # signature the runner calls uniformly.
        self.big = big
        # ENG-17: configurable opacity thresholds (defaults preserve the
        # published numbers).
        self.opacity_thresholds = tuple(opacity_thresholds)
        self.min_foreground_points = int(min_foreground_points)
        # ENG-18: per-object percentile (legacy default) or a fixed iso level.
        self.iso_percentile = float(iso_percentile)
        self.fixed_iso_level = None if fixed_iso_level is None else float(fixed_iso_level)
        self.mesh_method = mesh_method
        self.iso_rule = None
        self.last_opacity_threshold = None
        self.model = None
        self.mv_pipeline = None
        self.rays_embeddings = None
        self.opt = None
        self._lgm_dir: Path | None = None

    def _ensure_lgm_imports(self) -> None:
        # SEC-16: append (never prepend) so a planted module in a
        # world-writable clone dir cannot shadow a real dependency.
        for repo_name in ("LGM", "mvdream"):
            candidates = [
                c
                for c in [
                    Path(f"/tmp/{repo_name}"),
                    Path(f"/kaggle/working/{repo_name}"),
                    Path(__file__).resolve().parents[2] / repo_name,
                    Path(__file__).resolve().parents[3] / repo_name,
                ]
                if c.is_dir()
            ]
            if repo_name == "LGM" and candidates and self._lgm_dir is None:
                self._lgm_dir = candidates[0]
            extend_sys_path(*candidates)

    def load_model(self) -> None:
        # SEC-15: the xformers shim is scoped to this block and removed on exit,
        # so it cannot leak a fake API into unrelated imports.
        with lgm_xformers_shim():
            self._ensure_lgm_imports()
            from core.models import LGM
            from core.options import Options, config_defaults
            from diffusers import DDIMScheduler

            # ENG-45: import the download/checkpoint stack here, not at module
            # import, so importing this engine stays cheap.
            from huggingface_hub import hf_hub_download
            from mvdream.pipeline_mvdream import MVDreamPipeline
            from safetensors.torch import load_file

            print("[LGM] Loading U-Net from ashawkey/LGM …")
            self.opt = config_defaults["big"] if self.big else Options()
            # Inference does not compute training LPIPS loss; avoid loading ~550 MB VGG-16 weights.
            self.opt.lambda_lpips = 0.0
            self.model = LGM(self.opt)
            ckpt_path = hf_hub_download(
                repo_id="ashawkey/LGM",
                filename="model_fp16_fixrot.safetensors",
                revision="bc0097d24ffc5efc2e6a216edd579128f85f53ab",  # pinned SHA
            )
            ckpt = load_file(ckpt_path, device="cpu")
            model_sd = self.model.state_dict()

            # Warn about dropped keys
            dropped_keys = [k for k in ckpt.keys() if k not in model_sd]
            mismatched_shapes = [
                k for k in ckpt.keys() if k in model_sd and model_sd[k].shape != ckpt[k].shape
            ]
            if dropped_keys:
                print(
                    f"[LGM] WARNING: Dropping {len(dropped_keys)} checkpoint keys not in model: {dropped_keys[:5]}..."
                )
            if mismatched_shapes:
                print(
                    f"[LGM] WARNING: Dropping {len(mismatched_shapes)} checkpoint keys with shape mismatch: {mismatched_shapes[:5]}..."
                )

            filtered = {
                k: v for k, v in ckpt.items() if k in model_sd and model_sd[k].shape == v.shape
            }
            self.model.load_state_dict(filtered, strict=False)
            self.model = self.model.half().to(self.device).eval()

        print("[LGM] Loading ImageDream multi-view diffusion …")
        # SECURITY: Pin to a specific commit hash to prevent silent upstream changes.
        # The model ships custom code (mv_unet.py) that diffusers executes — this is
        # verified clean (no subprocess/eval/file writes/network calls), and pinning
        # the revision prevents the code from changing without our knowledge.
        from huggingface_hub import snapshot_download

        _mv_local = snapshot_download(
            "ashawkey/imagedream-ipmv-diffusers",
            revision="73a0341",  # pinned commit — do not change without security review
        )
        self.mv_pipeline = MVDreamPipeline.from_pretrained(
            _mv_local,
            torch_dtype=torch.float16,
            trust_remote_code=True,
        ).to(self.device)
        self.mv_pipeline.scheduler = DDIMScheduler.from_config(self.mv_pipeline.scheduler.config)
        self.rays_embeddings = self.model.prepare_default_rays(
            self.device, elevation=self.elevation
        )

        print("[LGM] Model loaded.")

    def predict(self, image: Image.Image, extract_mesh: bool = True) -> ReconstructionResult:
        import kiui
        import torch.nn.functional as F

        if self.model is None or self.mv_pipeline is None:
            self.load_model()

        # Deterministic seeds (mirrors spar3d_engine) — ImageDream multi-view
        # diffusion is stochastic without this.
        torch.manual_seed(42)
        np.random.seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)

        t0 = time.perf_counter()

        rgba = image.convert("RGBA")
        image_np = np.array(rgba)
        # ENG-05: use the shared thresholded + speckle-filtered mask instead of
        # treating every pixel below 248 as foreground (JPEG noise became mask).
        mask = image_np[..., -1] > 10
        if mask.mean() > 0.98:
            fg = derive_foreground_mask(image_np, filter_speckle=FILTER_SPECKLE)
            if fg.any():
                mask = fg

        image_np = kiui.op.recenter(image_np, mask, border_ratio=0.2)
        image_np = image_np.astype(np.float32) / 255.0
        if image_np.shape[-1] == 4:
            image_np = image_np[..., :3] * image_np[..., 3:4] + (1.0 - image_np[..., 3:4])

        mv_image = self.mv_pipeline(
            "",
            image_np,
            negative_prompt=LGM_NEGATIVE_PROMPT,
            guidance_scale=self.mv_guidance_scale,
            num_inference_steps=self.mv_num_inference_steps,
            elevation=self.elevation,
        )
        # ENG-14: ImageDream returns four views in (front, right, back, left)
        # order; LGM's input layout is (front, left, back, right), so index
        # 0 and 1 swap. reorder_mv_views validates the payload first.
        mv_image = reorder_mv_views(mv_image)
        t_mv = time.perf_counter()

        input_image = torch.from_numpy(mv_image).permute(0, 3, 1, 2).float().to(self.device)
        input_image = F.interpolate(
            input_image,
            size=(self.opt.input_size, self.opt.input_size),
            mode="bilinear",
            align_corners=False,
        )
        mean = torch.tensor([0.485, 0.456, 0.406], device=input_image.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=input_image.device).view(1, 3, 1, 1)
        input_image = (input_image - mean) / std
        input_image = torch.cat([input_image, self.rays_embeddings], dim=1).unsqueeze(0)

        # ENG-15: torch.autocast(device_type="cuda") raises on a CPU-only host.
        # Derive the type from the engine's actual device; "cuda:0" is a valid
        # torch device but not a valid autocast device_type.
        device_type = str(self.device).split(":")[0]
        with torch.no_grad():
            with torch.autocast(device_type=device_type, dtype=torch.float16):
                gaussians = self.model.forward_gaussians(input_image)

        t_unet = time.perf_counter()

        g = _flatten_gaussians(gaussians.detach().cpu().numpy())

        pos = g[:, 0:3]
        opa = g[:, 3:4]
        scl = g[:, 4:7]
        rot = g[:, 7:11]
        rgb = np.clip(g[:, 11:14], 0.0, 1.0)

        gaussians_out = GaussianCloud(
            positions=pos,
            scales=scl,
            rotations=rot,
            opacities=opa,
            sh_coeffs=rgb,
            sh_convention="rgb",
            scale_convention="linear",
            opacity_convention="linear",
        )
        # ENG-42: validate at the source rather than in export/rendering.
        gaussians_out.validate()

        # ENG-20: mesh extraction failure is recorded, not swallowed. The
        # Gaussians are still returned so the caller can fall back to them.
        mesh_error = None
        if extract_mesh:
            try:
                if self.mesh_method == "convert_nerf_uv":
                    mesh_out = self._convert_nerf_uv_mesh(gaussians_out)
                else:
                    mesh_out = self._gaussians_to_mesh(gaussians_out)
            except LgmMeshExtractionError as e:
                mesh_out = None
                mesh_error = str(e)
                print(f"[LGM] {mesh_error}")
        else:
            mesh_out = None

        latency = time.perf_counter() - t0
        free_cuda_cache()

        return ReconstructionResult(
            gaussians=gaussians_out,
            mesh=mesh_out,
            metadata={
                "engine": "LGM",
                "mesh_method": self.mesh_method,
                "elevation": self.elevation,
                "latency_s": round(latency, 3),
                "latency_mv_s": round(t_mv - t0, 3),
                "latency_unet_s": round(t_unet - t_mv, 3),
                "gaussian_count": len(pos),
                "opacity_threshold_used": self.last_opacity_threshold,
                "vertex_count": len(mesh_out.vertices) if mesh_out is not None else 0,
                "face_count": len(mesh_out.faces) if mesh_out is not None else 0,
                "has_vertex_colors": (mesh_out is not None and mesh_out.vertex_colors is not None),
                "mesh_error": mesh_error,
                "iso_rule": getattr(self, "iso_rule", None),
            },
        )

    def _gaussians_to_mesh(self, gaussians: GaussianCloud, resolution: int = 256) -> Mesh3D | None:
        try:
            import trimesh
            from scipy.spatial import cKDTree
            from skimage import measure

            pos_all = np.asarray(gaussians.positions, dtype=np.float32)
            opa_all = np.asarray(gaussians.opacities, dtype=np.float32).reshape(-1)
            rgb_all = np.clip(np.asarray(gaussians.sh_coeffs, dtype=np.float32), 0.0, 1.0)

            # ENG-17: these thresholds were hardcoded, so an object with an
            # unusual opacity distribution could land on a very different
            # foreground set from run to run. They are configurable, default to
            # the values that produced the published numbers, and the branch
            # that fired is recorded in the metadata.
            valid, opacity_threshold_used = _select_foreground(
                opa_all,
                min_points=self.min_foreground_points,
                thresholds=self.opacity_thresholds,
            )
            # ENG-17: record which branch fired so predict() can report it.
            self.last_opacity_threshold = opacity_threshold_used

            pos_fg = pos_all[valid]
            opa_fg = opa_all[valid]
            rgb_fg = rgb_all[valid]

            med = np.median(pos_fg, axis=0)
            dists = np.linalg.norm(pos_fg - med, axis=1)
            inlier = dists <= np.percentile(dists, 98.0)
            if inlier.sum() >= 50:
                pos_fg = pos_fg[inlier]
                opa_fg = opa_fg[inlier]
                rgb_fg = rgb_fg[inlier]

            pos_t = torch.from_numpy(pos_fg).float()
            opa_t = torch.from_numpy(opa_fg).float()

            pos_min, pos_max = pos_t.min(0)[0], pos_t.max(0)[0]
            pos_center = (pos_min + pos_max) / 2.0
            pos_scale = ((pos_max - pos_min).max() / 2.0) * 1.12
            pos_norm = (pos_t - pos_center) / (pos_scale + 1e-8)

            grid = torch.zeros((resolution, resolution, resolution), dtype=torch.float32)
            indices = ((pos_norm + 1.0) / 2.0 * (resolution - 1)).long().clamp(0, resolution - 1)
            grid.index_put_(
                (indices[:, 0], indices[:, 1], indices[:, 2]),
                opa_t,
                accumulate=True,
            )

            _k, _sigma = 7, 1.10
            _ax = torch.arange(_k, dtype=torch.float32) - (_k - 1) / 2.0
            _g = torch.exp(-(_ax**2) / (2.0 * (_sigma**2)))
            _g = (_g / _g.sum()).view(1, 1, _k, 1, 1)
            _pad = _k // 2
            g4 = grid.unsqueeze(0).unsqueeze(0)
            g4 = torch.nn.functional.conv3d(g4, _g, padding=(_pad, 0, 0))
            g4 = torch.nn.functional.conv3d(g4, _g.view(1, 1, 1, _k, 1), padding=(0, _pad, 0))
            g4 = torch.nn.functional.conv3d(g4, _g.view(1, 1, 1, 1, _k), padding=(0, 0, _pad))
            grid_np = g4[0, 0].cpu().numpy()

            nonzero = grid_np[grid_np > 1e-4]
            if len(nonzero) == 0:
                raise LgmMeshExtractionError(
                    "No foreground Gaussians above the opacity floor; nothing to mesh"
                )
            # ENG-18: the iso level was always the per-object 48th percentile,
            # so surface position was not comparable across objects. A fixed iso
            # changes the geometry, so it is opt-in; the default keeps the
            # per-object percentile that produced the published numbers.
            if self.fixed_iso_level is not None:
                iso = float(self.fixed_iso_level)
                self.iso_rule = f"fixed ({iso:.4f})"
            else:
                iso = float(np.percentile(nonzero, self.iso_percentile))
                self.iso_rule = f"percentile {self.iso_percentile:g} of non-zero density"

            # Always use skimage.measure.marching_cubes on CPU grid_np so vertex
            # coordinates stay in (ix, iy, iz) = (x, y, z) order without axis reversal!
            # Reverse face winding because grid_np has high opacity inside and low outside.
            try:
                verts, faces, _, _ = measure.marching_cubes(grid_np, iso)
            except Exception as e:
                raise LgmMeshExtractionError(f"Marching cubes failed: {e}") from e
            verts = verts.astype(np.float32)
            faces = np.ascontiguousarray(faces[:, [0, 2, 1]], dtype=np.int64)

            if len(verts) == 0 or len(faces) == 0:
                raise LgmMeshExtractionError("Marching cubes produced an empty mesh")

            verts = (verts / (resolution - 1) * 2.0 - 1.0) * pos_scale.numpy() + pos_center.numpy()

            tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
            # ENG-19: trimesh.split can return an empty list; max() over it would
            # raise. The len() guard covers that, but the bare except also hid real
            # failures — keep the cleanup best-effort yet diagnosable.
            try:
                parts = tm.split(only_watertight=False)
                if len(parts) > 1:
                    max_faces = max(len(p.faces) for p in parts)
                    kept = [p for p in parts if len(p.faces) >= max(40, int(max_faces * 0.08))]
                    if kept:
                        tm = trimesh.util.concatenate(kept)
                elif not parts:
                    print("[LGM] Island cleanup: split returned no parts; keeping the full mesh")
            except Exception as e:
                # Never fail the whole extraction over cosmetic island pruning.
                print(f"[LGM] Island cleanup skipped: {type(e).__name__}: {e}")

            verts_final = np.asarray(tm.vertices, dtype=np.float32)
            faces_final = np.asarray(tm.faces, dtype=np.int64)

            # Build the colour donor set from high-opacity core Gaussians only.
            # Low-opacity boundary splats are translucent fog and are the source
            # of the blue/teal colour cast on neutral objects.
            core_mask = opa_fg > 0.35
            if int(core_mask.sum()) < 100:
                core_mask = opa_fg > 0.20
            if int(core_mask.sum()) >= 100:
                pos_color, rgb_color, opa_color = (
                    pos_fg[core_mask],
                    rgb_fg[core_mask],
                    opa_fg[core_mask],
                )
            else:
                pos_color, rgb_color, opa_color = pos_fg, rgb_fg, opa_fg

            tree = cKDTree(pos_color)
            k = min(6, len(pos_color))
            dists_k, idx_k = tree.query(verts_final, k=k)
            if k == 1 or idx_k.ndim == 1:
                vertex_colors = np.clip(rgb_color[idx_k], 0.0, 1.0)
            else:
                weights = (opa_color[idx_k] ** 2) / (dists_k**2 + 1e-6)
                weights /= weights.sum(axis=1, keepdims=True)
                vertex_colors = np.clip(
                    (rgb_color[idx_k] * weights[..., None]).sum(axis=1), 0.0, 1.0
                )

            return Mesh3D(
                vertices=verts_final,
                faces=faces_final,
                vertex_colors=vertex_colors.astype(np.float32),
            )
        except Exception as e:
            # ENG-20: a bare except that printed and returned None meant the
            # runner recorded a NaN CD with no structured error. Raise so the
            # caller can distinguish "no mesh" from "mesh extraction failed".
            raise LgmMeshExtractionError(
                f"LGM mesh extraction failed: {type(e).__name__}: {e}"
            ) from e

    def _convert_nerf_uv_mesh(self, gaussians: GaussianCloud) -> Mesh3D:
        """Issue #379: run official LGM convert.py (NeRF -> MC -> nvdiffrast UV mesh)."""
        import trimesh

        from ..export.ply_exporter import export_ply

        lgm_dir = self._lgm_dir
        if lgm_dir is None:
            self._ensure_lgm_imports()
            lgm_dir = self._lgm_dir
        convert_py = (lgm_dir / "convert.py") if lgm_dir is not None else None
        if convert_py is None or not convert_py.is_file():
            raise LgmMeshExtractionError("LGM convert.py not found in LGM repository path")

        preset = "big" if self.big else "small"
        with tempfile.TemporaryDirectory() as tmpdir:
            ply_path = Path(tmpdir) / "lgm_gaussians.ply"
            glb_path = Path(tmpdir) / "lgm_gaussians.glb"
            export_ply(gaussians, str(ply_path))
            proc = subprocess.run(
                [sys.executable, str(convert_py), preset, "--test_path", str(ply_path)],
                cwd=str(lgm_dir),
                capture_output=True,
                text=True,
                timeout=600,
            )
            if proc.returncode != 0 or not glb_path.is_file():
                tail = (proc.stderr or proc.stdout or "").strip()[-400:]
                raise LgmMeshExtractionError(
                    f"LGM convert.py failed (rc={proc.returncode}): {tail}"
                )

            loaded = trimesh.load(str(glb_path), force="mesh")
            verts = np.asarray(loaded.vertices, dtype=np.float32)
            faces = np.asarray(loaded.faces, dtype=np.int64)
            vis = getattr(loaded, "visual", None)
            uv = getattr(vis, "uv", None)
            mat = getattr(vis, "material", None)
            tex = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
            if tex is not None and hasattr(tex, "copy"):
                tex = tex.copy()
            vcols = None
            if hasattr(vis, "vertex_colors") and vis.vertex_colors is not None:
                vc = np.asarray(vis.vertex_colors, dtype=np.float32)[:, :3]
                if len(vc) == len(verts):
                    vcols = vc / 255.0 if vc.max() > 1.0 else vc

            self.iso_rule = "convert_nerf_uv"
            return Mesh3D(
                vertices=verts,
                faces=faces,
                vertex_colors=vcols,
                uv_coords=(
                    np.asarray(uv, dtype=np.float32)
                    if uv is not None and len(uv) == len(verts)
                    else None
                ),
                texture_map=tex if isinstance(tex, Image.Image) else None,
            )

    def render_gaussian_view(
        self,
        gaussians: GaussianCloud,
        azimuth_deg: float = 65.0,
        elevation_deg: float = 15.0,
        radius: float = 1.5,
        resolution: int = 512,
    ) -> np.ndarray:
        """Issue #386: render LGM's native 3D Gaussians via official GaussianRenderer."""
        self._ensure_lgm_imports()
        from core.gs import GaussianRenderer
        from core.options import Options, config_defaults
        from kiui.cam import orbit_camera

        opt = self.opt or (config_defaults["big"] if self.big else Options())
        gs_renderer = GaussianRenderer(opt)

        pos = np.asarray(gaussians.positions, dtype=np.float32)
        opa = np.asarray(gaussians.opacities, dtype=np.float32).reshape(-1, 1)
        scl = np.asarray(gaussians.scales, dtype=np.float32)
        rot = np.asarray(gaussians.rotations, dtype=np.float32)
        rgb = np.asarray(gaussians.sh_coeffs, dtype=np.float32)
        if getattr(gaussians, "sh_convention", "sh_dc") == "sh_dc":
            rgb = np.clip(rgb * 0.28209479177387814 + 0.5, 0.0, 1.0)
        packed = np.concatenate([pos, opa, scl, rot, rgb], axis=1)
        gs_t = torch.from_numpy(packed).unsqueeze(0).to(self.device)

        pose = orbit_camera(elevation_deg, azimuth_deg, radius)
        cam_poses = torch.from_numpy(pose).unsqueeze(0).to(self.device)
        cam_poses[:, :3, 1:3] *= -1

        tan_half_fov = np.tan(0.5 * np.deg2rad(opt.fovy))
        proj = torch.zeros(4, 4, dtype=torch.float32, device=self.device)
        proj[0, 0] = 1.0 / tan_half_fov
        proj[1, 1] = 1.0 / tan_half_fov
        proj[2, 2] = (opt.zfar + opt.znear) / (opt.zfar - opt.znear)
        proj[3, 2] = -(opt.zfar * opt.znear) / (opt.zfar - opt.znear)
        proj[2, 3] = 1.0

        cam_view = torch.inverse(cam_poses).transpose(1, 2)
        cam_view_proj = cam_view @ proj
        cam_pos = -cam_poses[:, :3, 3]
        out = gs_renderer.render(
            gs_t,
            cam_view.unsqueeze(0),
            cam_view_proj.unsqueeze(0),
            cam_pos.unsqueeze(0),
            scale_modifier=1.0,
        )
        img = (out["image"].squeeze(1).squeeze(0).permute(1, 2, 0).clamp(0, 1) * 255.0).byte()
        pil = Image.fromarray(img.detach().cpu().numpy()).resize(
            (resolution, resolution), Image.LANCZOS
        )
        return np.asarray(pil, dtype=np.uint8)

    def unload_model(self) -> None:
        """ENG-09: drop the pipelines and free cached CUDA blocks."""
        import gc

        super().unload_model()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

    def get_engine_info(self) -> dict[str, Any]:
        return {
            "name": "LGM",
            "paper": "arXiv:2402.05054",
            "hf_repo": "ashawkey/LGM",
            "canonical_bounds": "[-1.0, 1.0]^3",
            "output_format": "GaussianCloud (65,536 splats) + MC/NeRF Mesh3D",
        }
