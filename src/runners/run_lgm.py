"""Detached standalone runner for LGM (arXiv:2402.05054v1, #390)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .common import add_common_runner_args, run_detached_engine


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run LGM benchmark in an isolated process.")
    add_common_runner_args(parser, default_output="outputs/lgm_only")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--elevation",
        type=float,
        default=None,
        help="Camera elevation passed to ImageDream & Plucker rays (defaults to --input-elevation).",
    )
    parser.add_argument("--mv-guidance-scale", type=float, default=5.0)
    parser.add_argument("--mv-steps", type=int, default=30)
    parser.add_argument(
        "--mesh-method",
        choices=("proxy_mc", "convert_nerf_uv"),
        default="proxy_mc",
    )
    parser.add_argument("--eval-gaussian-nvs", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    args = build_parser().parse_args(argv)

    from ..engines.lgm_engine import LGMEngine

    elevation = args.input_elevation if args.elevation is None else float(args.elevation)
    engine = LGMEngine(
        device=args.device,
        mv_guidance_scale=args.mv_guidance_scale,
        mv_num_inference_steps=args.mv_steps,
        elevation=elevation,
        mesh_method=args.mesh_method,
    )
    results_path = run_detached_engine(engine, "LGM", args)

    if args.eval_gaussian_nvs:
        from PIL import Image

        from ..data.manifests import manifest_object_ids
        from ..evaluation.metrics import compute_lpips, compute_psnr
        from ..evaluation.psnr_lpips import compute_ssim

        out_dir = Path(results_path).parent
        gs_scores = []
        for sid in manifest_object_ids(args.manifest)[
            : args.num_samples if args.num_samples is not None else None
        ]:
            gt_path = out_dir / "qualitative" / sid / "gt_novel.png"
            inp_path = out_dir / "qualitative" / sid / "input.png"
            if not (gt_path.exists() and inp_path.exists()):
                continue
            recon = engine.predict(Image.open(inp_path).convert("RGBA"), extract_mesh=False)
            if recon.gaussians is None:
                continue
            gs_rgb = engine.render_gaussian_view(
                recon.gaussians,
                azimuth_deg=args.eval_azimuth,
                elevation_deg=args.eval_elevation,
                resolution=256,
            )
            gt_rgb = Image.open(gt_path).convert("RGB").resize((256, 256), Image.LANCZOS)
            gs_scores.append(
                {
                    "sample_id": sid,
                    "psnr_gs": compute_psnr(gs_rgb, gt_rgb),
                    "lpips_gs": compute_lpips(gs_rgb, gt_rgb),
                    "ssim_gs": compute_ssim(gs_rgb, gt_rgb),
                }
            )
        (out_dir / "lgm_gaussian_nvs.json").write_text(
            json.dumps(gs_scores, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
