# AGENTS.md — Authoritative Project Context for AI Agents

## 1. Project Identity
- **Repository:** `image-to-3d-benchmark` (`https://github.com/anubhavaanand/Project-red-2d-to-3d`)
- **Author:** Anubhav Anand (Amity University Uttar Pradesh)
- **Workspace Root:** the directory that contains this repository checkout (the author's is `/home/anubhavanand/Desktop/reasearch papers/`; yours will differ).
- **Repo Root:** the root of this checkout — the directory holding `AGENTS.md`, `pyproject.toml` and `src/`. All paths in this file are **repository-relative** unless stated otherwise.
- **Paper Location:** `../paper/` relative to the repo root (local-only by design; excluded via `.gitignore`). It is not present in a fresh clone.

## 2. Core Architecture & Evaluated Paradigms
1. **TripoSR (`src/engines/triposr_engine.py`)**: Feed-forward DINOv1 -> 16-layer Triplane Transformer -> NeRF MLP -> 256^3 Marching Cubes mesh with interior-normal multi-sample color queries.
2. **LGM (`src/engines/lgm_engine.py`)**: ImageDream 4-view diffusion -> Asymmetric U-Net -> 65,536 3D Gaussians -> foreground-filtered (`opa_all > 0.10`) 256^3 Gaussian-smoothed Marching Cubes at the 48th-percentile iso with a 7-tap Gaussian (`_k = 7, _sigma = 1.10`), coloured via k = 6 opacity-weighted core splats (`core_mask = opa_fg > 0.35`, falling back to `> 0.20` when fewer than 100 core splats survive) so halo fog never donates blue/teal.
3. **TRELLIS (`src/engines/trellis_engine.py`)**: DINOv2 -> Sparse Structure Flow (G_S) + SLat Flow (G_L) at 12 + 12 steps (CFG 7.5 / 3.0) -> 256^3 FlexiCubes decoder with built-in T4 staged CPU/GPU offload (staged_offload=True) and 3-channel vertex_attrs[:, :3] colors (`SH2RGB` via `_SH_C0`).
4. **SPAR3D (`src/engines/spar3d_engine.py`)**: Point diffusion (512 albedo points) -> Triplane transformer -> DMTet mesh + PBR material generation (Run 2 isolated kernel).
5. **SF3D (`src/engines/sf3d_engine.py`)**: DINOv2 + LRM-style transformer -> DMTet mesh (Paradigm-1 ablation: DMTet vs Marching Cubes).

## 3. Locked Evaluation Protocol (`src/evaluation/benchmark_runner.py`)
- **Preprocessing (`src/preprocessing/background_removal.py`)**: Segments foreground via `rembg` (`isnet-general-use`) and returns a true `RGBA` image (alpha=0 on background, alpha=255 on foreground) so each engine's native foreground cropper (`resize_foreground`, `kiui.op.recenter`, `preprocess_image`) and background compositor (0.5 grey for TripoSR, white for LGM/TRELLIS) operate accurately.
- **3D Geometry Metrics**: 10,000 surface points sampled uniformly, centered at centroid, normalized to the unit sphere (99.5th-percentile radius). Aligned via Stage A (`72` candidate 3D rotations: 6 principal axis-up orientations x 12 yaw steps, subsampled to `ALIGNMENT_SUBSAMPLE_POINTS = 2,048` for the candidate search) + 5-iteration Kabsch ICP under un-halved **symmetric mean Chamfer Distance** (`CD = mean(d1) + mean(d2)`) and F-Score@{0.1, 0.2, 0.5}. Under `use_vis_transform_for_metrics=False` (default at `HEAD`), geometry metrics always use Stage A.
- **2D Perceptual Metrics (PSNR, LPIPS, SSIM)**: Stage B searches `120` upright-locked candidates (`24` yaw x `5` pitch bases: `0`, `+/-15` deg around X/Z, `cos >= 0.82`) with `0.12` color penalty + 5-iteration Kabsch ICP for rendering/export (`*_mesh.obj`). Both predicted and GT meshes are rendered at 65-degree azimuth / 15-degree elevation, 2x supersampled (512 -> 256 Lanczos), white background, with three-point studio lighting (ambient 0.45, key 0.85, fill 0.35, rim 0.25, distance 2.45, yfov 49.1). Quantitative `v2.1` runs use default `single_gamma=False`, whereas qualitative showcase renders use `--single-gamma` (`EVAL-36`).
- **Disk Hygiene**: the final runs use `BenchmarkRunner(save_mesh_limit=100)`, exporting raw `*_mesh.obj` for every object, while PNG renders and JSON metrics are written for every evaluated sample. Budget disk accordingly at 100 objects x 4 engines.

## 4. Current Status & Known Deviations (Audited 2026-12-07)
- **Resolved on `main` (`c8dd7c8`)**: TRELLIS `SH2RGB` color transform, `12+12` step default, `LGM` runner `--input-elevation 15.0`, `PLY` sh/scale/opacity conventions, white-object border floodfill (`src/engines/_mask.py`), `SPAR3D` `estimate_illumination=True`, `Stage A` metric lock (`use_vis_transform_for_metrics=False`), `--single-gamma`, and clean `v2.1` manifest (`datasets/gso_eval_v2_clean.json`).
- **Open renderer/protocol nuances**:
  - **2D quantitative sRGB gamma**: `ProtocolConfig.single_gamma` defaults `False`, so metric renders carry the legacy `vc_srgb**2.2` + `_srgb_encode_u8` pipeline (`single_gamma=True` applies only when `--single-gamma` is passed).
  - **Engine paper-vs-wrapper deviations**: (1) **LGM** uses a `256^3` isotropic density-grid proxy instead of `convert.py`'s Instant-NGP + `nvdiffrast` mesh path (`app.py` still defaults `elevation=0.0`, while detached `run_lgm.py` uses `15.0`); (2) **TRELLIS** transfers k=8 IDW vertex colors instead of `to_glb` UV baking; (3) **TripoSR** queries `[-0.5, 0.5]^3` (vs `0.87` upstream) with `CHECK_WINDING=0` and 3-depth inward-normal queries.
- **Packaging and provenance updates (2026-12-09)**: `gradio>=6,<7` resolves with the Pillow floor, and the Gradio theme moved to `launch()` for Gradio 6. Core-only tests skip the API import test when the optional `torch` dependency is absent. `results/mesh_manifest_v21.csv` records all 400 v2.1 OBJ hashes; `results/bootstrap_cis_4engines.json` records paired object-bootstrap intervals.
