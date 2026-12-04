# PROJECT STATUS & HANDOFF (Updated 2026-10-17)

> **Historical document.** The protocol numbers below (36-pose search, σ = 1.5 smoothing,
> k = 4 colour transfer) describe an intermediate state. The final protocol is defined by
> commit `09131e61` and documented in the repository README (72-pose search, k = 7 / σ = 1.10,
> k = 6 colour transfer, 8 + 8 TRELLIS steps). Keep this file for run history only.

## 1. Current Milestone Summary
- **v54 Smoke Run (Oct 16, 2026)**: Completed 10/10 objects across all 3 core engines (TripoSR, LGM, TRELLIS) on a single 15.6 GB Tesla T4 with zero OOMs (analysis/v54_smoke_results/).
- **Post-v54 Forensic Audit & Codebase Rewrite (Oct 17, 2026)**:
  1. Fixed BackgroundRemover.remove() wiping out the RGBA alpha mask (which previously prevented TripoSR and LGM from cropping/centering the foreground and forced TripoSR onto a white background instead of its training 0.5 mid-grey background).
  2. Fixed LGM mesh extraction (alpha > 0.05 foreground filtering before bounding-box normalization, sigma=1.5 smoothing, 35th-percentile Marching Cubes iso-level, tm.split() floater removal, and k=4 inverse-distance 3-channel RGB coloring).
  3. Fixed TripoSR vertex coloring via multi-depth inward-normal triplane NeRF queries.
  4. Unified 36-pose + 3-step Kabsch ICP alignment under symmetric mean CD for all engines, rotating pred_mesh.vertices prior to novel-view rendering.
  5. Integrated staged_offload=True directly into TrellisEngine and added Spar3dEngine (src/engines/spar3d_engine.py).
  6. Cleaned workspace clutter into _archive_cleanup/ and synchronized kaggle/kernel.ipynb with kaggle_push/kernel.ipynb.

## 2. Next Execution Steps
- **Run 1 (Core 3 Engines — TripoSR, LGM, TRELLIS)**: Push kaggle_push/kernel.ipynb (with rebuilt image-to-3d-benchmark-code.tar.gz) to verify the vibrant colored renders on 10 objects, then run all 100 curated objects in handpicked.txt.
- **Run 2 (4th Engine — SPAR3D)**: Run Spar3dEngine in an isolated second kernel (setuptools==69.5.1 + uv_unwrapper) and merge spar3d_results.json.

---

## 3. Audit Addendum (2026-12-04) — Post-Remediation Bugs & Paper-Alignment Findings
An end-to-end audit of `HEAD` (`abb5c6a` / `daedb0d`), the four vendored upstream repos (`../engines/`), and the four core papers (`../paper/reference_papers/core_papers/`) identified why current outputs degrade or diverge from the original papers:

1. **Code bugs at `HEAD`:**
   - **TRELLIS color corruption (`src/engines/trellis_engine.py:349-367`):** Commit `0695c1cd` removed `sh_c0 = 0.28209479177387814` (`SH2RGB`), feeding raw SH DC coefficients into `[0, 1]` vertex colors.
   - **Alignment drift (`src/evaluation/benchmark_runner.py:591`):** Un-gated `EVAL-02` change (`best_R_vis`/`best_t_vis`) breaks reproduction of the frozen `09131e61` CSVs.
   - **White-object foreground loss (`src/engines/_mask.py`, `app.py:304-308`):** Fallback `rgb < 248` strips white/bright objects when alpha is absent or flattened to white.
   - **PLY export mismatch (`src/export/ply_exporter.py`):** Writes activated linear scales/opacities verbatim (instead of `log`/`inverse_sigmoid`) and writes LGM `[0, 1]` RGB under `"sh_dc"`.
   - **Renderer over-lighting & vertex-color gamma (`src/evaluation/benchmark_runner.py:705-770`):** Washes out bright vertex-colored meshes (notably TRELLIS).
2. **Architecture-vs-paper deviations:**
   - **LGM (`2402.05054`):** Uses a `256^3` isotropic point-center proxy mesh instead of `convert.py`'s GS-rendered Instant-NGP + `nvdiffrast` refinement, and fixes `elevation=0.0`.
   - **TRELLIS (`2412.01506`):** Batch2/UI runs `8+8` steps (paper: `50`, `example.py`: `12+12`) and uses k-NN vertex coloring instead of `to_glb` multi-view UV texture baking.
   - **SPAR3D (`2501.04689`):** Passes `estimate_illumination=False`, disabling intrinsic delighting and leaving highlights baked into albedo.
   - **TripoSR (`2403.02151`):** Closest to upstream, differing only in `skimage` MC, origin-volume winding check (`CHECK_WINDING=0`), and 3-depth inward-normal color queries.

See `../../docs/PROJECT_COMPLETION_ROADMAP.md` for the full IEEE paper completion plan and Path A (re-run) vs. Path B (freeze `09131e61` + patch prose) decision gate.
