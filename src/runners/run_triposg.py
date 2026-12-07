"""Detached standalone runner for TripoSG (arXiv:2502.06608)."""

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
        description="Run TripoSG geometry-only benchmark in an isolated process."
    )
    add_common_runner_args(parser, default_output="outputs/triposg_only")
    parser.set_defaults(manifest=_DEFAULT_PILOT_MANIFEST)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--repo-dir", type=Path, default=None)
    parser.add_argument("--model-id", default="VAST-AI-Research/TripoSG")
    parser.add_argument("--num-inference-steps", type=int, default=50)
    parser.add_argument("--guidance-scale", type=float, default=7.0)
    parser.add_argument("--faces", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> None:
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    args = build_parser().parse_args(argv)

    from ..engines.triposg_engine import TripoSGEngine

    engine = TripoSGEngine(
        device=args.device,
        repo_dir=args.repo_dir,
        model_id=args.model_id,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        faces=args.faces,
        seed=args.seed,
    )
    run_detached_engine(engine, "TripoSG", args)


if __name__ == "__main__":
    main()
