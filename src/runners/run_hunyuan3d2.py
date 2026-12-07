"""Detached standalone runner for Hunyuan3D-2.0 / 2.0-Shape (arXiv:2501.12202)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from .common import add_common_runner_args, run_detached_engine

_DEFAULT_PILOT_MANIFEST = (
    Path(__file__).resolve().parents[2] / "datasets" / "gso_2025_pilot_10.json"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Hunyuan3D-2 benchmark in an isolated process."
    )
    add_common_runner_args(parser, default_output="outputs/hunyuan3d2_only")
    parser.set_defaults(manifest=_DEFAULT_PILOT_MANIFEST)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--repo-dir", type=Path, default=None)
    parser.add_argument("--model-id", default="tencent/Hunyuan3D-2")
    parser.add_argument("--subfolder", default="hunyuan3d-dit-v2-0")
    parser.add_argument("--with-texture", action="store_true")
    parser.add_argument(
        "--no-staged-offload", dest="staged_offload", action="store_false", default=True
    )
    parser.add_argument("--num-inference-steps", type=int, default=30)
    parser.add_argument("--octree-resolution", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> None:
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    args = build_parser().parse_args(argv)

    from ..engines.hunyuan3d2_engine import Hunyuan3D2Engine

    engine = Hunyuan3D2Engine(
        device=args.device,
        repo_dir=args.repo_dir,
        model_id=args.model_id,
        subfolder=args.subfolder,
        with_texture=args.with_texture,
        staged_offload=args.staged_offload,
        num_inference_steps=args.num_inference_steps,
        octree_resolution=args.octree_resolution,
        seed=args.seed,
    )
    engine_name = "Hunyuan3D-2.0" if args.with_texture else "Hunyuan3D-2.0-Shape"
    run_detached_engine(engine, engine_name, args)


if __name__ == "__main__":
    main()
