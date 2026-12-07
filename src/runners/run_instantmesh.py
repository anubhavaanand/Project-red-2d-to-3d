"""Detached standalone runner for InstantMesh (arXiv:2404.07191)."""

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
        description="Run InstantMesh textured benchmark in an isolated process."
    )
    add_common_runner_args(parser, default_output="outputs/instantmesh_only")
    parser.set_defaults(manifest=_DEFAULT_PILOT_MANIFEST)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--repo-dir", type=Path, default=None)
    parser.add_argument("--config-path", default="configs/instant-mesh-large.yaml")
    parser.add_argument("--diffusion-steps", type=int, default=75)
    parser.add_argument(
        "--no-staged-offload", dest="staged_offload", action="store_false", default=True
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> None:
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    args = build_parser().parse_args(argv)

    from ..engines.instantmesh_engine import InstantMeshEngine

    engine = InstantMeshEngine(
        device=args.device,
        repo_dir=args.repo_dir,
        config_path=args.config_path,
        diffusion_steps=args.diffusion_steps,
        seed=args.seed,
        staged_offload=args.staged_offload,
    )
    run_detached_engine(engine, "InstantMesh", args)


if __name__ == "__main__":
    main()
