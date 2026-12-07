"""Shared execution harness for detached single-engine benchmark runners (#390, #392)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]


def add_common_runner_args(parser: argparse.ArgumentParser, default_output: str) -> None:
    """Register standard dataset, manifest, pose, and output CLI options."""
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("/tmp/data/gso"),
        help="Root directory holding GSO <object_id>/{images,meshes} assets.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "datasets" / "gso_eval_v2_clean.json",
        help="Dataset manifest JSON (e.g. datasets/gso_eval_v2_clean.json or gso_smoke_v2.json).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(default_output),
        help="Directory for JSON metrics, renders, and exported meshes.",
    )
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--num-points", type=int, default=10000)
    parser.add_argument("--save-mesh-limit", type=int, default=100)
    parser.add_argument("--max-wall-minutes", type=float, default=None)
    parser.add_argument("--input-azimuth", type=float, default=20.0)
    parser.add_argument("--input-elevation", type=float, default=15.0)
    parser.add_argument("--eval-azimuth", type=float, default=65.0)
    parser.add_argument("--eval-elevation", type=float, default=15.0)
    parser.add_argument(
        "--use-vis-transform-for-metrics",
        action="store_true",
        help="Opt into EVAL-02 visual-locked alignment for 3D metrics (default: CD-optimal).",
    )
    parser.add_argument(
        "--include-input-view-metrics",
        action="store_true",
        help="Also score additive 20-deg input-view PSNR/LPIPS/SSIM columns (Option C, #375).",
    )
    parser.add_argument(
        "--single-gamma",
        action="store_true",
        help="Remove double sRGB encoding on vertex-colored prediction renders (EVAL-36).",
    )
    parser.add_argument(
        "--skip-ingest",
        action="store_true",
        help="Skip HuggingFace GSO download/rendering and use existing assets on disk.",
    )
    parser.add_argument(
        "--skip-validate",
        action="store_true",
        help="Skip post-run validate_results.py completeness gate.",
    )
    parser.add_argument(
        "--bg-backend",
        choices=("rembg", "transparent_background"),
        default="rembg",
        help="Foreground matting backend (default: rembg; transparent_background matches SPAR3D run.py).",
    )
    parser.add_argument(
        "--geometry-only",
        action="store_true",
        help="Evaluate shape geometry only (leave perceptual 2D metrics NaN; Stage-2 geometry track).",
    )


def _ensure_torch_legacy_utils() -> None:
    """Bind ``torch._utils`` when PyTorch 2.11+ omits it from lazy ``__getattr__`` lookups."""
    import importlib

    try:
        import torch

        if not hasattr(torch, "_utils"):
            torch._utils = importlib.import_module("torch._utils")
    except Exception:
        pass


def run_detached_engine(engine: Any, engine_name: str, args: argparse.Namespace) -> Path:
    """Prepare manifest data, execute ``BenchmarkRunner`` for one engine, and validate output."""
    _ensure_torch_legacy_utils()
    from ..data.gso_ingest import ensure_gso_assets
    from ..data.manifests import manifest_object_ids
    from ..evaluation.benchmark_runner import BenchmarkRunner, ProtocolConfig

    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute() and not manifest_path.exists():
        candidate = REPO_ROOT / manifest_path
        if candidate.exists():
            manifest_path = candidate

    target_ids = manifest_object_ids(manifest_path)
    num_samples = len(target_ids) if args.num_samples is None else int(args.num_samples)

    if not args.skip_ingest:
        ensure_gso_assets(
            args.dataset_dir,
            manifest_path,
            num_samples=num_samples,
            input_azimuth_deg=args.input_azimuth,
            input_elevation_deg=args.input_elevation,
            eval_azimuth_deg=args.eval_azimuth,
            eval_elevation_deg=args.eval_elevation,
        )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_json = out_dir / f"{engine_name.lower()}_results.json"

    engine_info = engine.get_engine_info() if hasattr(engine, "get_engine_info") else {}
    is_geom_only = bool(getattr(args, "geometry_only", False)) or (
        engine_info.get("track") == "geometry_only"
    )

    protocol = ProtocolConfig(
        use_vis_transform_for_metrics=bool(args.use_vis_transform_for_metrics),
        include_input_view_metrics=bool(args.include_input_view_metrics),
        single_gamma=bool(getattr(args, "single_gamma", False)),
        geometry_only=is_geom_only,
    )

    runner = BenchmarkRunner(
        dataset_path=args.dataset_dir,
        engines=[engine],
        num_samples=num_samples,
        num_points=int(args.num_points),
        output_dir=out_dir,
        resume_json_path=results_json if results_json.exists() else None,
        save_mesh_limit=int(args.save_mesh_limit),
        max_wall_minutes=args.max_wall_minutes,
        protocol=protocol,
        manifest_path=manifest_path,
        bg_backend=getattr(args, "bg_backend", "rembg"),
    )
    runner.run()
    runner.save_results(results_json.name)

    if not args.skip_validate:
        validator = REPO_ROOT / "scripts" / "validate_results.py"
        cmd = [
            sys.executable,
            str(validator),
            str(results_json),
            "--engine",
            engine_name,
        ]
        if args.num_samples is None:
            cmd.extend(["--manifest", str(manifest_path)])
        else:
            cmd.append("--partial")
        if is_geom_only:
            cmd.append("--geometry-only")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        print(proc.stdout.strip())
        if proc.returncode != 0:
            raise RuntimeError(
                f"Results validation failed for {engine_name} ({results_json}): "
                f"{proc.stdout} {proc.stderr}"
            )

    provenance = {
        "engine": engine_name,
        "manifest": str(manifest_path),
        "num_samples": num_samples,
        "bg_backend": getattr(args, "bg_backend", "rembg"),
        "input_pose_deg": {"azimuth": args.input_azimuth, "elevation": args.input_elevation},
        "eval_pose_deg": {"azimuth": args.eval_azimuth, "elevation": args.eval_elevation},
        "engine_info": engine.get_engine_info() if hasattr(engine, "get_engine_info") else {},
    }
    (out_dir / f"{engine_name.lower()}_run_meta.json").write_text(
        json.dumps(provenance, indent=2),
        encoding="utf-8",
    )
    return results_json
