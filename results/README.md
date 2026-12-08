# Results

This directory holds the measured benchmark data (`v2.1`, synced from the validated 400-evaluation run on `datasets/gso_eval_v2_clean.json`).

## Canonical files

| File | Rows | What it is |
|---|---:|---|
| `unified_results_4engines.csv` | 40 | Canonical-10 subset: 10 `v2.1` GSO objects × 4 engines (`TripoSR`, `LGM`, `SPAR3D`, `TRELLIS`), filtered directly from the 400-row `v2.1` run (`9` original canonical objects + `Chefmate_8_Frypan`) |
| `unified_results_4engines_100obj.csv` | 400 | Full `v2.1` run: 100 objects × 4 engines (`79` `core_clean`, `10` `stress_concave_thin`, `6` `stress_specular_metallic`, `5` `stress_white_albedo`; 0 failures) |
| `unified_table_4engines.tex` | — | LaTeX table generated from the canonical-10 `v2.1` CSV (`ddof=1`) |
| `unified_table_4engines_100obj.tex` | — | LaTeX table generated from the `n = 100` `v2.1` CSV (`ddof=1`) |

Both CSVs come from the same validated 400-evaluation `v2.1` dataset (`kaggle_runs_v2/merged_400_v21/unified_4models_v21.csv`), enriched with vertex/face counts and exported `.obj` file sizes from `staged_v21`.

## Protocol summary

- **Normalization:** bbox-center + 99.5th-percentile radius scaling (`10,000` uniformly sampled surface points; no PCA axis alignment).
- **Stage A (3D metrics):** `72`-pose rotation search (`6` axis-up orientations × `12` azimuths, subsampled to `2,048` candidate points) + `5`-iteration Kabsch ICP under symmetric un-halved sum Chamfer Distance (`mean(d(P->G)) + mean(d(G->P))`) and F-Score@`{0.1, 0.2, 0.5}`.
- **Stage B (2D rendering & OBJ export):** `120`-candidate upright-locked rotation search (`24` yaw × `5` pitch bases: `0°`, `±15°` X/Z, `cos >= 0.82`) with `0.12` color penalty + `5`-iteration Kabsch ICP; renders `2x`-supersampled (`512 -> 256` Lanczos) novel views at `Az=65°, El=15°` for `psnr`, `lpips`, and `ssim`.

## Mesh manifest

`mesh_manifest.csv` archives the earlier published `v35` (`09131e61568d98401e71861bc27fdce6637b2f20`) 400-mesh export manifest (`*_mesh.obj` byte size, SHA-256, vertex and face counts).

**Provenance columns:** `code_sha` (40-char commit SHA) and `protocol_version` (`v35`).

**The `path` column is relative to the Kaggle run root, which is not in this repository.** Paths look like `batch1_100obj_v35/outputs/...`, and neither `batch1_100obj_v35/` nor `batch2_100obj_v35/` exists here. To resolve a path, download the run tree and join it:

```python
run_root = Path("/path/to/kaggle_runs")   # contains batch1_100obj_v35/ and batch2_100obj_v35/
mesh = run_root / row["path"]
```

The `run_root` column names the top-level directory each row belongs to, so the expected root is explicit without opening the CSV.

## Columns

`engine`, `sample_id`, `regime`, `latency_s`, `preprocess_latency_s`, `total_latency_s`, `vram_peak_gb`, `vram_reserved_gb`, `alignment_failed`, `chamfer_distance`, `f_score_0.1`, `f_score_0.2`, `f_score_0.5`, `psnr`, `lpips`, `ssim`, `metadata`, `vertex_count`, `face_count`, `mesh_size_mb`.

`vram_peak_gb` is `torch.cuda.max_memory_allocated()` (live tensor allocations), while `vram_reserved_gb` is `torch.cuda.max_memory_reserved()` (PyTorch's caching allocator footprint, closer to `nvidia-smi` device memory usage). `metadata` is valid JSON (`json.loads(row["metadata"])`). `alignment_failed` is `true` only when a mesh cannot be aligned (`<engine>_unaligned_mesh.obj`).
