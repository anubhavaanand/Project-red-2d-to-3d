# Image-to-3D Unified Benchmark

[![CI](https://github.com/anubhavaanand/Project-red-2d-to-3d/actions/workflows/ci.yml/badge.svg)](https://github.com/anubhavaanand/Project-red-2d-to-3d/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

![Animated ASCII portal scene](assets/ascii-hero.gif)

![Animated ASCII benchmark banner](assets/ascii-benchmark.gif)

A reproducible, ground-truth-referenced benchmark for feed-forward single-image 3D reconstruction. Four representative paradigms are evaluated on Google Scanned Objects (GSO) under one locked protocol, on a single 16 GB NVIDIA Tesla T4: **400 evaluations** (100 objects × 4 engines), **0 failures**.

The benchmark measures geometry (Chamfer Distance, F-Score), appearance (PSNR, LPIPS), cost (latency, peak VRAM), and output topology — then tests the ranking with paired significance tests rather than reporting means alone.

> Manuscript: *Benchmarking Feed-Forward Single-Image 3D Reconstruction Across Triplane, Gaussian, Point-Aware, and Structured Latent Paradigms* (under review).

## Evaluated paradigms

| Engine | Representation | Decoder | Reference |
|---|---|---|---|
| **TripoSR** | Implicit triplane NeRF | 256³ Marching Cubes | [arXiv:2403.02151](https://arxiv.org/abs/2403.02151) |
| **LGM** | Multi-view 3D Gaussian Splatting | Foreground-filtered density Marching Cubes | [arXiv:2402.05054](https://arxiv.org/abs/2402.05054) |
| **SPAR3D** | Point-aware diffusion + deformable tetrahedra | DMTet + PBR UV baking | [arXiv:2501.04689](https://arxiv.org/abs/2501.04689) |
| **TRELLIS** | Sparse structured latents + rectified flow | FlexiCubes | [arXiv:2412.01506](https://arxiv.org/abs/2412.01506) |

**Also implemented, not part of the headline run:**

| Engine | Representation | Decoder | Status | Reference |
|---|---|---|---|---|
| **SF3D** | DINOv2 + LRM-style transformer | DMTet + spherical-Gaussian delighting | Paradigm-1 ablation only — **no** rows in `unified_results_4engines_100obj.csv` | [arXiv:2408.00653](https://arxiv.org/abs/2408.00653) |

SF3D exists as a first-class engine (`src/engines/sf3d_engine.py`, `EngineType.SF3D`, `SF3DEngine` exported from `src.engines`) and shares TripoSR's paradigm with a different decoder, which is why it is kept for the DMTet-vs-Marching-Cubes ablation. It is deliberately **excluded** from every headline number: the 400 evaluations, the significance tests and the figures are all TripoSR / LGM / SPAR3D / TRELLIS. Installing it needs a CUDA build — see `docs/COMPILE.md` and `pip install -e ".[sf3d]"`.

## Headline results (n = 100, GSO v2.1)

Measured on a Tesla T4 (15.6 GB) with the locked `v2.1` protocol below (`results/unified_results_4engines_100obj.csv`, `ddof=1`). Best per column in **bold**.

| Engine | CD ↓ | F@0.1 ↑ | PSNR ↑ | LPIPS ↓ | Latency (s) | Peak VRAM (GB) | Median CD |
|---|---:|---:|---:|---:|---:|---:|---:|
| TripoSR | 0.1302 ± 0.0762 | 0.7977 ± 0.2160 | 19.69 ± 3.08 | 0.2156 ± 0.0827 | **3.65 ± 0.30** | **2.32** | 0.1055 |
| LGM | 0.1432 ± 0.0625 | 0.7563 ± 0.1669 | 18.11 ± 2.68 | 0.2873 ± 0.0741 | 11.13 ± 1.27 | 5.17 | 0.1317 |
| SPAR3D | 0.1123 ± 0.0582 | 0.8399 ± 0.1670 | 18.88 ± 3.19 | 0.2072 ± 0.0755 | 35.53 ± 0.69 | 10.01 | 0.0984 |
| TRELLIS | **0.0786 ± 0.0370** | **0.9348 ± 0.1095** | **20.54 ± 3.34** | **0.1734 ± 0.0630** | 26.08 ± 7.60 | 6.52 mean / 8.16 max | **0.0687** |

TRELLIS is best on 70/100 objects by CD and 67 outright (70 including ties) by F@0.1. SPAR3D is second on CD, F@0.1, F@0.2, and LPIPS and produces the most compact OBJ meshes (2.15 ± 1.12 MB).

## Statistical significance

Two-sided paired Wilcoxon signed-rank tests over the 100 shared `v2.1` objects:

- TRELLIS vs SPAR3D on CD: **p = 6.84 × 10⁻¹³**
- TRELLIS vs LGM on CD: **p = 7.12 × 10⁻¹⁸**
- TRELLIS vs TripoSR on CD: **p = 5.94 × 10⁻¹⁴**
- SPAR3D vs LGM on CD: **p = 3.22 × 10⁻⁸**
- LGM vs TripoSR on CD: p = 3.30 × 10⁻² (paired PSNR **p = 5.08 × 10⁻¹⁴**, LPIPS **p = 1.56 × 10⁻¹⁶**)

Paired object-bootstrap 95% confidence intervals for mean CD (10,000 resamples, seed 42, `results/bootstrap_cis_4engines.json`): TRELLIS [0.0717, 0.0862], SPAR3D [0.1013, 0.1241], TripoSR [0.1155, 0.1453], LGM [0.1315, 0.1560].

## Protocol

- **Sampling** — 10,000 surface points per mesh, centroid-centered, normalized to the unit sphere at the 99.5th-percentile radius. Note the two-stage rule: mesh vertices are normalised by **bounding-box centre**, then the points sampled from that mesh are re-normalised by **centroid**. The rendered/exported mesh therefore follows the bounding-box convention while CD/F-score use the centroid convention.
- **Alignment** — Stage A (`use_vis_transform_for_metrics=False`) runs a 72-candidate rotation search (6 principal axis-up orientations × 12 yaw steps) followed by 5-iteration Kabsch ICP, scored by un-halved symmetric mean Chamfer Distance (`mean(d1) + mean(d2)`). Both clouds are subsampled to **2,048 points** for the ICP candidate search (seed 0) while the reported metrics use the full 10,000; the subsample size is configurable via `alignment_subsample_points` on `BenchmarkRunner` (default 2048). Stage B runs a 120-candidate upright-locked search (24 yaw × 5 pitch bases: `0°`, `±15°` around X/Z) with a 0.12 color penalty + 5-iteration Kabsch ICP for rendering and OBJ export.
- **Rendering** — one novel view at 65° azimuth / 15° elevation, rendered at 2× and Lanczos-downsampled to 256², under three-point studio lighting (ambient 0.45, key 0.85, fill 0.35, rim 0.25, distance 2.45, yfov 49.1°); quantitative `v2.1` metrics keep default `single_gamma=False`, while qualitative tiles use `--single-gamma`.
- **LGM proxy mesh** — opacity filter α > 0.10, 98th-percentile spatial trim, 3D Gaussian smoothing (k = 7, σ = 1.10), 256³ Marching Cubes at the 48th percentile, floater pruning, and k = 6 opacity-weighted color transfer from core Gaussians (α > 0.35, fallback α > 0.20).
- **TRELLIS** — 12 + 12 sampling steps (CFG 7.5 / 3.0) with staged CPU–GPU offloading.
- **PSNR** — computed on the 256² novel-view renders. A pixel-perfect match returns the documented cap of **100 dB** rather than infinity, so aggregates stay finite; the cap is recorded in `metadata` per sample.

## Repository layout

```text
image-to-3d-benchmark/
├── README.md
├── LICENSE                       # MIT (code only; weights keep their own terms)
├── CITATION.cff
├── SECURITY.md                   # vulnerability reporting policy
├── AGENTS.md                     # technical context for contributors/agents
├── app.py                        # Gradio demo
├── handpicked.txt                # curated 100-object GSO catalog
├── gso_catalog.txt               # full GSO identifier list
├── docs/
│   ├── COMPILE.md                # CUDA extension build guide
│   └── PROJECT_STATUS.md         # historical run log
├── kaggle/
│   ├── triposr_only/             # isolated TripoSR detached Kaggle kernel
│   ├── lgm_only/                 # isolated LGM detached Kaggle kernel
│   ├── trellis_only/             # isolated TRELLIS detached Kaggle kernel
│   └── spar3d_only/              # isolated SPAR3D detached Kaggle kernel
├── results/
│   ├── README.md                            # which files are canonical
│   ├── unified_results_4engines.csv         # canonical-10 subset (40 rows)
│   ├── unified_results_4engines_100obj.csv  # n = 100 (400 evaluations)
│   ├── mesh_manifest_v21.csv                # SHA-256 for all 400 v2.1 OBJs
│   └── bootstrap_cis_4engines.json          # paired bootstrap 95% CIs
├── scripts/
│   ├── merge_batches.py            # merge per-engine JSON into the unified CSV/TeX
│   ├── validate_results.py         # results CSV contract (400 rows, 4 engines)
│   ├── check_release.py            # release gate (48 checks)
│   ├── build_mesh_manifest_v21.py  # SHA-256 manifest for the 400 v2.1 OBJs
│   ├── bootstrap_cis.py            # paired object-bootstrap CIs
│   └── rebuild_figures.py
├── datasets/                     # GSO evaluation manifests
├── examples/                     # sample input images
├── notebooks/                    # Colab demo
├── src/
│   ├── engines/                  # one module per paradigm
│   ├── evaluation/               # CD, F-score, PSNR/LPIPS, runner
│   ├── preprocessing/            # rembg foreground segmentation
│   ├── export/                   # GLB / PLY writers
│   └── api/server.py
└── gso1000/                      # 1000-object catalog selection tooling
```

## Installation

```bash
# Core: evaluation harness, metrics, result CSV tooling (no torch, no GPU stack)
pip install -e .

# Inference stack (torch + engine-side deps, CPU wheels by default)
pip install -e ".[engines]"

# Optional slices
pip install -e ".[app]"        # Gradio demo (engines + gradio)
pip install -e ".[api]"        # FastAPI server (engines + fastapi/uvicorn)
pip install -e ".[notebooks]"  # Kaggle/Colab kernel glue
pip install -e ".[sf3d]"       # SF3D prerequisites (see COMPILE.md for CUDA build)
pip install -e ".[dev]"        # lint/test/security tooling

# Everything above
pip install -e ".[all]"
```

**Pick one, do not run both.** `pip install -e ".[...]"` resolves through
`pyproject.toml` and is the canonical install. `requirements.txt` is the exact
pinned set used for the published runs, kept for reproducibility; installing it
*after* the extras can downgrade a package the extras resolved, so use it only
inside a clean environment.

**Reproducible installs (PKG-15).** `requirements/lock-core.txt` is a fully
hashed lockfile (uv `--generate-hashes`) for the core slice — the evaluation
harness, metrics and result tooling, with no torch. Use it when two machines must
agree exactly:

```bash
make install-core   # core stack, no torch
make lock           # regenerate it from pyproject.toml (needs uv)
```

The `engines`, `app`, `api`, `notebooks` and `sf3d` extras are deliberately
**not** locked. They all pull in torch and its CUDA tree, and they contain git
dependencies (`flash-attn`, `diff-gaussian-rasterization`, `diffoctreerast`) that
cannot be hashed; a lockfile for them would be ~2 GB and would just duplicate the
engine install. Follow `docs/COMPILE.md` for those.

## Reproducing the benchmark

Local run over a few objects:

```python
from src.engines.triposr_engine import TriposrEngine
from src.evaluation.benchmark_runner import BenchmarkRunner

runner = BenchmarkRunner(
    dataset_path="./data/gso",          # GSO meshes + rendered conditioning views
    engines=[TriposrEngine()],
    num_samples=10,
    num_points=10_000,
    output_dir="outputs",
)
df = runner.run()
print(runner.get_summary_df())
```

Full runs are executed in isolated 1-engine-per-batch Kaggle T4 kernels (2 GPU slots at a time):

```bash
kaggle kernels push -p kaggle/triposr_only   # TripoSR
kaggle kernels push -p kaggle/lgm_only       # LGM
kaggle kernels push -p kaggle/trellis_only   # TRELLIS
kaggle kernels push -p kaggle/spar3d_only    # SPAR3D (requires HF_TOKEN secret)
```

Each kernel runs `python -m src.runners.run_<engine>` against `datasets/gso_eval_v2_clean.json` (or `datasets/gso_smoke_v2.json` for smoke runs). Download the four per-engine output trees into `kaggle_runs/{triposr,lgm,trellis,spar3d}_only/outputs` to merge and regenerate figures:

```bash
python scripts/merge_batches.py ../kaggle_runs/triposr_only/outputs \
                                 ../kaggle_runs/lgm_only/outputs \
                                 ../kaggle_runs/trellis_only/outputs \
                                 ../kaggle_runs/spar3d_only/outputs \
                                 --out ../merged_v2
python scripts/rebuild_figures.py        # --root/--csv/--gso-dir/--out-dir override the paths
```

### Figure provenance

`paper/` is gitignored (see `.gitignore`), so the rendered figures under
`paper/figures/` are **not versioned**. The canonical, reviewable inputs are
committed instead:

- `results/unified_results_4engines_100obj.csv` — the 400-evaluation `v2.1` results (`unified_results_4engines.csv` holds the canonical-10 `40`-row subset).
- `results/mesh_manifest_v21.csv` & `results/bootstrap_cis_4engines.json` — SHA-256 hashes for all 400 `v2.1` OBJs and paired bootstrap 95% CIs (`scripts/build_mesh_manifest_v21.py`, `scripts/bootstrap_cis.py`).
- `scripts/rebuild_figures.py` — the figure generator, pinned to the run directories in `ENGINE_QUAL_DIRS`.

To identify the exact figure used for a paper revision, record the output of:

```bash
sha256sum paper/figures/fig2_pareto_2panel.pdf paper/figures/gso_cvpr_showcase_8obj.png
```

alongside the `code_sha` of the run in the paper's reproducibility notes. Reviewers
can then re-run `rebuild_figures.py` against the same CSV and confirm the hashes match.

## Data

- **GSO** — Google Scanned Objects, CC-BY 4.0. Download instructions follow the original release; meshes are read from `data/gso/<object_id>/meshes/model.obj`.
- **Canonical 10** — the cross-paradigm subset used for the paper's n = 10 block.
- **100-object catalog** — `handpicked.txt`; the wider 1,000-object selection tooling lives in `gso1000/`.

## Results

See [results/README.md](results/README.md) for the canonical CSV/TeX files and the difference between the canonical-10 and n = 100 runs. Large per-run render dumps are kept out of git.

## Citation

```bibtex
@misc{anand2026image3d,
  title  = {Benchmarking Feed-Forward Single-Image 3D Reconstruction Across
            Triplane, Gaussian, Point-Aware, and Structured Latent Paradigms},
  author = {Anand, Anubhav},
  year   = {2026},
  note   = {Manuscript under review},
  url    = {https://github.com/anubhavaanand/Project-red-2d-to-3d}
}
```

The current release is [`v2.1.0`](https://github.com/anubhavaanand/Project-red-2d-to-3d/releases/tag/v2.1.0), the `v2.1` 100-object 400-evaluation dataset. The earlier [`v1.0.0`](https://github.com/anubhavaanand/Project-red-2d-to-3d/releases/tag/v1.0.0) tag is a superseded manuscript snapshot. Current manuscript numbers come from the `v2.1` 400-evaluation dataset (`results/unified_results_4engines_100obj.csv`, manifest `results/mesh_manifest_v21.csv`), produced across two engine-code revisions: `3d6df8abba38e91be3e165584ba9eb174b593595` (364 base runs = 91 objects × 4 engines) and `6ee7431c85feebc9590d7aba34c58c31c20b1350` (36 Track-A replacement runs = 9 objects × 4 engines). The earlier published `v35` 400-mesh manifest archived in `results/mesh_manifest.csv` was produced at code commit `09131e61568d98401e71861bc27fdce6637b2f20`.

## Contributing

Bug reports, protocol questions and reproduction issues are welcome via
[GitHub Issues](https://github.com/anubhavaanand/Project-red-2d-to-3d/issues).
Before opening a PR, run the local gates from the repository root:

```bash
python3 -m pytest tests/ -q
ruff check src/ tests/ scripts/
ruff format --check src/ tests/ scripts/
python3 scripts/validate_results.py results/unified_results_4engines_100obj.csv
```

Engine adapters deliberately deviate from their upstream papers in a few places;
those deviations are documented in [`AGENTS.md`](AGENTS.md) §4 and are not bugs.
To report a security issue privately, see [`SECURITY.md`](SECURITY.md).

## License and model terms

The benchmark harness in this repository is released under the [MIT License](LICENSE). That license does not extend to third-party model weights, third-party source code, or the GSO dataset. Evaluated models retain their original licenses — several are non-commercial — so check each model card before redistributing weights or derivative meshes. GSO assets are CC-BY 4.0.
