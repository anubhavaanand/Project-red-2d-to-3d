#!/usr/bin/env python3
"""Memory-safe CPU rerender of saved *_mesh.obj files with single-gamma output.

Re-renders each saved prediction mesh at 65deg az / 15deg el, 256px, computes
foreground mean_luma / chroma / fg_frac and PSNR & SSIM vs gt_novel.png, and
writes results into <out-dir>/<sample_id>/psnr_ssim_chroma.json WITHOUT touching
the original kaggle renders. Each mesh is loaded, rendered and released before
the next one, so peak memory stays low.

Usage:
    PYOPENGL_PLATFORM=egl python scripts/rerender_saved_objs.py \\
        --kaggle-dir /path/to/kaggle_runs_v2 \\
        --out-dir /path/to/merged_400/rerender_single_gamma_preview \\
        [--limit N] | [--sample-ids] [--engines TRELLIS LGM ...] [--modes legacy,fixed]

Exit codes: 0 all ok, 1 some renders failed, 2 no meshes found.
"""

from __future__ import annotations

import argparse
import gc
import json
import numpy as np
import os
import sys
from pathlib import Path


def _parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kaggle-dir", required=True, help="root of kaggle_runs_v2")
    ap.add_argument("--out-dir", required=True, help="output dir for single-gamma preview")
    ap.add_argument("--gt-dir", default=None, help="GSO data dir; default <ws>/data/gso")
    ap.add_argument("--limit", type=int, default=None, help="max samples")
    ap.add_argument("--sample-ids", nargs="*", default=None, help="restrict to these sample ids")
    ap.add_argument("--engines", nargs="*", default=["TripoSR", "LGM", "SPAR3D", "TRELLIS"])
    ap.add_argument("--modes", default="legacy,fixed", help="comma list of legacy,fixed")
    ap.add_argument("--save-pngs", action="store_true", help="also write rendered PNGs")
    return ap.parse_args(argv)


def _stub_optional_deps():
    """Stub heavy optional deps (torch/lpips/rembg) so the renderer imports on CPU."""
    import types
    import importlib.util

    for name in ("torch", "lpips", "rembg"):
        if importlib.util.find_spec(name) is None and name not in sys.modules:
            mod = types.ModuleType(name)
            if name == "torch":
                mod.cuda = types.SimpleNamespace(is_available=lambda: False, device_count=lambda: 0)
            sys.modules[name] = mod


def _fg_stats(img):
    import numpy as np

    a = np.asarray(img, dtype=np.float32)
    fg = np.min(a, axis=-1) < 250.0
    if fg.sum() == 0:
        return {"mean_luma": float("nan"), "chroma": float("nan"), "fg_frac": 0.0}
    luma = 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]
    chroma = a.max(-1) - a.min(-1)
    return {
        "mean_luma": float(luma[fg].mean()),
        "chroma": float(chroma[fg].mean()),
        "fg_frac": float(fg.mean()),
    }


def _psnr(a, b):
    import numpy as np

    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    mse = ((a - b) ** 2).mean()
    return float("inf") if mse == 0 else float(10.0 * np.log10(255.0 ** 2 / mse))


def _ssim(a, b):
    from skimage.metrics import structural_similarity as s

    import numpy as _np
    return float(s(_np.asarray(a), _np.asarray(b), channel_axis=-1, data_range=255))


def _load_meshobj(br, path):
    """Load a saved *_mesh.obj into a Mesh3D without keeping trimesh objects alive."""
    import numpy as np
    import trimesh

    tm = trimesh.load(str(path), force="mesh")
    if tm is None or len(getattr(tm, "faces", [])) == 0:
        return None
    vis = getattr(tm, "visual", None)
    vc = None
    if vis is not None and getattr(vis, "vertex_colors", None) is not None:
        vc = np.asarray(vis.vertex_colors)[:, :3]
    mesh = br.Mesh3D(
        vertices=np.asarray(tm.vertices, dtype=np.float32).copy(),
        faces=np.asarray(tm.faces, dtype=np.int64).copy(),
        vertex_colors=vc.copy() if vc is not None else None,
    )
    del tm, vis, vc
    return mesh


def main(argv=None):
    args = _parse_args(argv)
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

    _stub_optional_deps()
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.evaluation import benchmark_runner as br

    from PIL import Image
    import numpy as np

    kaggle = Path(args.kaggle_dir)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    qual_roots = []
    for root in sorted(kaggle.glob("*/outputs/*/qualitative")):
        qual_roots.append(root)
    if not qual_roots:
        print("[rerender] no */outputs/*/qualitative dirs under", kaggle)
        return 2

    records = []
    n_done = n_fail = 0

    for qual in qual_roots:
        sids = sorted(p.name for p in qual.iterdir() if p.is_dir())
        if args.sample_ids:
            sids = [s for s in sids if s in set(args.sample_ids)]
        if args.limit is not None:
            sids = sids[: args.limit]

        for sid in sids:
            sdir = qual / sid
            gt_png = sdir / "gt_novel.png"
            if not gt_png.is_file():
                continue
            ref_gt = np.asarray(Image.open(gt_png).convert("RGB").resize((256, 256)))

            objs = []
            for eng in args.engines:
                p = sdir / f"{eng}_mesh.obj"
                if p.is_file():
                    objs.append((eng, p))
            if not objs:
                continue

            sample_dir = out_root / sid
            sample_dir.mkdir(parents=True, exist_ok=True)

            for eng, p in objs:
                mesh = _load_meshobj(br, p)
                if mesh is None:
                    n_fail += 1
                    continue
                for mode in modes:
                    single_gamma = mode == "fixed"
                    img = br.render_novel_view_same_bg(
                        mesh, already_normalized=True, single_gamma=single_gamma
                    )
                    if img is None:
                        n_fail += 1
                        gc.collect()
                        continue
                    s = _fg_stats(img)
                    rec = {
                        "sample_id": sid,
                        "engine": eng,
                        "source_obj": str(p),
                        "mode": mode,
                        "psnr": round(_psnr(img, ref_gt), 4),
                        "ssim": round(_ssim(img, ref_gt), 6),
                        "mean_luma": round(s["mean_luma"], 3),
                        "chroma": round(s["chroma"], 3),
                        "fg_frac": round(s["fg_frac"], 5),
                    }
                    records.append(rec)
                    n_done += 1
                    if args.save_pngs:
                        Image.fromarray(img).save(sample_dir / f"{eng}_{mode}.png")
                    del img
                del mesh
                gc.collect()

            if records:
                metrics = [r for r in records if r["sample_id"] == sid]
                (sample_dir / "psnr_ssim_chroma.json").write_text(
                    json.dumps(metrics, indent=2)
                )

    (out_root / "summary.json").write_text(json.dumps(records, indent=2))
    print(f"[rerender] done: {n_done} renders, {n_fail} failures, {len(records)} records")
    print(f"[rerender] summary -> {out_root / 'summary.json'}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
