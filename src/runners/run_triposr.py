"""Detached standalone runner for TripoSR (arXiv:2403.02151v1, #390)."""

from __future__ import annotations

import argparse
import os

from .common import add_common_runner_args, run_detached_engine


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run TripoSR benchmark in an isolated process.")
    add_common_runner_args(parser, default_output="outputs/triposr_only")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--surface-color-only", action="store_true")
    parser.add_argument("--bake-texture", action="store_true")
    parser.add_argument("--texture-resolution", type=int, default=1024)
    return parser


def main(argv: list[str] | None = None) -> None:
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    args = build_parser().parse_args(argv)

    from ..engines.triposr_engine import TriposrEngine

    engine = TriposrEngine(
        device=args.device,
        chunk_size=args.chunk_size,
        resolution=args.resolution,
        surface_color_only=args.surface_color_only,
        bake_texture=args.bake_texture,
        texture_resolution=args.texture_resolution,
    )
    run_detached_engine(engine, "TripoSR", args)


if __name__ == "__main__":
    main()
