"""Detached standalone runner for TRELLIS (arXiv:2412.01506v1, #390)."""

from __future__ import annotations

import argparse
import os

from .common import add_common_runner_args, run_detached_engine


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run TRELLIS benchmark in an isolated process.")
    add_common_runner_args(parser, default_output="outputs/trellis_only")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-format", choices=("mesh", "gaussian"), default="mesh")
    parser.add_argument("--sparse-steps", type=int, default=12)
    parser.add_argument("--slat-steps", type=int, default=12)
    parser.add_argument("--sparse-cfg", type=float, default=7.5)
    parser.add_argument("--slat-cfg", type=float, default=3.0)
    parser.add_argument("--bake-uv-texture", action="store_true")
    parser.add_argument("--texture-size", type=int, default=1024)
    parser.add_argument("--no-staged-offload", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    # Set TRELLIS backend variables before importing trellis (freezes at import, #394)
    os.environ.setdefault("ATTN_BACKEND", "xformers")
    os.environ.setdefault("SPCONV_ALGO", "native")

    args = build_parser().parse_args(argv)

    from ..engines.trellis_engine import TrellisEngine

    engine = TrellisEngine(
        device=args.device,
        output_format=args.output_format,
        slat_steps=args.slat_steps,
        sparse_steps=args.sparse_steps,
        sparse_cfg_strength=args.sparse_cfg,
        slat_cfg_strength=args.slat_cfg,
        staged_offload=not args.no_staged_offload,
        bake_uv_texture=args.bake_uv_texture,
        texture_size=args.texture_size,
    )
    run_detached_engine(engine, "TRELLIS", args)


if __name__ == "__main__":
    main()
