"""Detached standalone runner for SPAR3D (arXiv:2501.04689v1, #390)."""

from __future__ import annotations

import argparse
import os

from .common import add_common_runner_args, run_detached_engine


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run SPAR3D benchmark in an isolated process.")
    add_common_runner_args(parser, default_output="outputs/spar3d_only")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--texture-resolution", type=int, default=1024)
    parser.add_argument("--low-vram-mode", action="store_true")
    parser.add_argument("--foreground-ratio", type=float, default=1.3)
    parser.add_argument(
        "--legacy-no-delight",
        action="store_true",
        help="Disable SPAR3D illumination/delighting estimation (legacy mode).",
    )
    parser.add_argument("--remesh", choices=("none", "triangle", "quad"), default="none")
    parser.add_argument("--remesh-vertex-count", type=int, default=-1)
    parser.add_argument(
        "--autocast",
        action="store_true",
        help="Run SPAR3D under torch.amp.autocast('cuda') matching upstream run.py.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    args = build_parser().parse_args(argv)

    from ..engines.spar3d_engine import Spar3dEngine

    engine = Spar3dEngine(
        device=args.device,
        texture_resolution=args.texture_resolution,
        low_vram_mode=args.low_vram_mode,
        foreground_ratio=args.foreground_ratio,
        estimate_illumination=not args.legacy_no_delight,
        remesh=args.remesh,
        remesh_vertex_count=args.remesh_vertex_count,
        use_autocast=args.autocast,
    )
    run_detached_engine(engine, "SPAR3D", args)


if __name__ == "__main__":
    main()
