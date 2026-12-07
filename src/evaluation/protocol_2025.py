"""Stage 2 Protocol-Locked Configuration & 2025 Model Registry.

Freezes the cross-paradigm GSO evaluation protocol across both tracks
(`geometry_only` shape DiTs and `textured` end-to-end pipelines) so 2025
architectures (Hunyuan3D-2/2.1, TripoSG, Direct3D-S2, Sparc3D, LATTICE,
InstantMesh, SF3D) are benchmarked comparably against our Paper 1 baselines
under NVIDIA Tesla T4 (sm_75, 14.56 GiB usable VRAM) hardware bounds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

TrackType = Literal["geometry_only", "textured"]


@dataclass(frozen=True)
class Stage2ProtocolLock:
    """Locked Stage-2 evaluation constants matching Paper 1 (DEFAULT_PROTOCOL)."""

    manifest_pilot: str = "datasets/gso_2025_pilot_10.json"
    manifest_full: str = "datasets/gso_eval_v2_clean.json"
    num_surface_points: int = 10000
    icp_iterations: int = 5
    alignment_yaw_steps: int = 12
    visual_yaw_steps: int = 24
    upright_cos_threshold: float = 0.82
    color_penalty_weight: float = 0.12
    use_vis_transform_for_metrics: bool = False
    single_gamma_for_qualitative: bool = True
    seed: int = 42
    seed_policy: str = "fixed_per_object"
    t4_usable_vram_gib: float = 14.56
    pilot_required_count: int = 10


LOCKED_STAGE2_PROTOCOL = Stage2ProtocolLock()


@dataclass(frozen=True)
class EngineSpec2025:
    """Frozen specification and T4 feasibility contract for a benchmark engine."""

    engine_id: str
    paper_title: str
    arxiv_id: str
    repo_url: str
    track: TrackType
    paradigm: str
    param_scale: str
    requires_flash_attn_sm80: bool
    turing_fallback_backend: str | None
    requires_staged_offload: bool
    t4_tier: Literal["native_t4", "offload_t4", "a100_or_quantized_t4"]
    anchor_from_v21: bool = False


ENGINE_REGISTRY_2025: dict[str, EngineSpec2025] = {
    # Paper 1 anchors preserved at v2.1
    "TRELLIS": EngineSpec2025(
        engine_id="TRELLIS",
        paper_title="Structured 3D Latents for Scalable and Versatile 3D Generation",
        arxiv_id="2412.01506",
        repo_url="https://github.com/microsoft/TRELLIS",
        track="textured",
        paradigm="SLAT Flow (12+12) + FlexiCubes",
        param_scale="1.2B",
        requires_flash_attn_sm80=False,
        turing_fallback_backend="xformers",
        requires_staged_offload=True,
        t4_tier="offload_t4",
        anchor_from_v21=True,
    ),
    "SPAR3D": EngineSpec2025(
        engine_id="SPAR3D",
        paper_title="SPAR3D: Stable Point-Aware Reconstruction of 3D Objects",
        arxiv_id="2501.04689",
        repo_url="https://github.com/Stability-AI/stable-point-aware-3d",
        track="textured",
        paradigm="Point-E Prior + DMTet PBR",
        param_scale="0.5B",
        requires_flash_attn_sm80=False,
        turing_fallback_backend="sdpa",
        requires_staged_offload=False,
        t4_tier="native_t4",
        anchor_from_v21=True,
    ),
    # Textured 2024/2025 candidates
    "InstantMesh": EngineSpec2025(
        engine_id="InstantMesh",
        paper_title="InstantMesh: Efficient 3D Mesh Generation with Sparse-view LRMs",
        arxiv_id="2404.07191",
        repo_url="https://github.com/TencentARC/InstantMesh",
        track="textured",
        paradigm="Multi-view Diffusion + FlexiCubes LRM",
        param_scale="0.5B",
        requires_flash_attn_sm80=False,
        turing_fallback_backend="sdpa",
        requires_staged_offload=False,
        t4_tier="native_t4",
    ),
    "Hunyuan3D-2.0": EngineSpec2025(
        engine_id="Hunyuan3D-2.0",
        paper_title="Hunyuan3D 2.0: Scaling Diffusion Models for High Resolution Textured 3D",
        arxiv_id="2501.12202",
        repo_url="https://github.com/Tencent-Hunyuan/Hunyuan3D-2",
        track="textured",
        paradigm="Shape DiT + Hunyuan3D-Paint",
        param_scale="1.1B+paint",
        requires_flash_attn_sm80=False,
        turing_fallback_backend="sdpa",
        requires_staged_offload=True,
        t4_tier="a100_or_quantized_t4",
    ),
    "Hunyuan3D-2.1": EngineSpec2025(
        engine_id="Hunyuan3D-2.1",
        paper_title="Hunyuan3D 2.1: Production-Ready PBR Material",
        arxiv_id="2506.15442",
        repo_url="https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1",
        track="textured",
        paradigm="Shape DiT + Multi-view PBR Paint",
        param_scale="shape+PBR",
        requires_flash_attn_sm80=False,
        turing_fallback_backend="sdpa",
        requires_staged_offload=True,
        t4_tier="a100_or_quantized_t4",
    ),
    # Geometry-only 2025 foundation models
    "TripoSG": EngineSpec2025(
        engine_id="TripoSG",
        paper_title="TripoSG: High-Fidelity 3D Shape Synthesis using Large-Scale Rectified Flow",
        arxiv_id="2502.06608",
        repo_url="https://github.com/VAST-AI-Research/TripoSG",
        track="geometry_only",
        paradigm="1.5B Rectified Flow SDF",
        param_scale="1.5B",
        requires_flash_attn_sm80=False,
        turing_fallback_backend="sdpa",
        requires_staged_offload=False,
        t4_tier="native_t4",
    ),
    "Hunyuan3D-2.0-Shape": EngineSpec2025(
        engine_id="Hunyuan3D-2.0-Shape",
        paper_title="Hunyuan3D 2.0: Hunyuan3D-DiT Shape Stage",
        arxiv_id="2501.12202",
        repo_url="https://github.com/Tencent-Hunyuan/Hunyuan3D-2",
        track="geometry_only",
        paradigm="Flow-based Shape DiT (No Paint)",
        param_scale="1.1B",
        requires_flash_attn_sm80=False,
        turing_fallback_backend="sdpa",
        requires_staged_offload=False,
        t4_tier="native_t4",
    ),
    "Direct3D-S2": EngineSpec2025(
        engine_id="Direct3D-S2",
        paper_title="Direct3D-S2: Gigascale 3D Generation Made Easy with Spatial Sparse Attention",
        arxiv_id="2505.17412",
        repo_url="https://github.com/DreamTechAI/Direct3D-S2",
        track="geometry_only",
        paradigm="Spatial Sparse Attention (1024^3)",
        param_scale="sparse-DiT",
        requires_flash_attn_sm80=True,
        turing_fallback_backend="sdpa",
        requires_staged_offload=True,
        t4_tier="a100_or_quantized_t4",
    ),
    "Sparc3D": EngineSpec2025(
        engine_id="Sparc3D",
        paper_title="Sparc3D: Sparse Representation and Construction for High-Resolution 3D Shapes",
        arxiv_id="2505.14521",
        repo_url="https://lizhihao6.github.io/Sparc3D",
        track="geometry_only",
        paradigm="Sparconv-VAE + Sparse Cube Flow",
        param_scale="sparse-DiT",
        requires_flash_attn_sm80=True,
        turing_fallback_backend="sdpa",
        requires_staged_offload=True,
        t4_tier="a100_or_quantized_t4",
    ),
    "LATTICE": EngineSpec2025(
        engine_id="LATTICE",
        paper_title="LATTICE: Democratize High-Fidelity 3D Generation at Scale",
        arxiv_id="2512.03052",
        repo_url="https://lattice3d.github.io",
        track="geometry_only",
        paradigm="Voxel Anchor + Fine Geometry Flow",
        param_scale="2B-4.5B",
        requires_flash_attn_sm80=True,
        turing_fallback_backend="sdpa",
        requires_staged_offload=True,
        t4_tier="a100_or_quantized_t4",
    ),
}


def _is_finite_number(val: object) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def validate_2025_run_row(
    row: dict,
    protocol: Stage2ProtocolLock = LOCKED_STAGE2_PROTOCOL,
    registry: dict[str, EngineSpec2025] = ENGINE_REGISTRY_2025,
) -> list[str]:
    """Validate one Stage-2 evaluation output record against track and VRAM contracts."""
    errors: list[str] = []
    engine = row.get("engine")
    if engine not in registry:
        return [f"Unknown engine '{engine}' not registered in ENGINE_REGISTRY_2025"]

    spec = registry[engine]
    if row.get("track") != spec.track:
        errors.append(f"Track mismatch for {engine}: got {row.get('track')}, expected {spec.track}")

    vram = row.get("vram_peak_gb")
    if not _is_finite_number(vram) or float(vram) <= 0.0:
        errors.append(f"Invalid vram_peak_gb={vram!r}")
    elif float(vram) > protocol.t4_usable_vram_gib and spec.t4_tier != "a100_or_quantized_t4":
        errors.append(
            f"{engine} VRAM {vram} GiB exceeds T4 ceiling {protocol.t4_usable_vram_gib} GiB"
        )

    for gcol in ("chamfer_distance", "f_score_0.1", "f_score_0.2"):
        if not _is_finite_number(row.get(gcol)):
            errors.append(f"Non-finite or missing geometry metric {gcol}={row.get(gcol)!r}")

    if spec.track == "textured":
        for pcol in ("psnr", "lpips", "ssim"):
            if not _is_finite_number(row.get(pcol)):
                errors.append(f"Textured track {engine} missing finite {pcol}={row.get(pcol)!r}")
    else:
        for pcol in ("psnr", "lpips", "ssim"):
            if row.get(pcol) is not None and not (
                isinstance(row.get(pcol), float) and math.isnan(row.get(pcol))
            ):
                errors.append(
                    f"Geometry-only engine {engine} must leave {pcol} unset/NaN (got {row.get(pcol)!r})"
                )

    return errors
