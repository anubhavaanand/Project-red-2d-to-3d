#!/usr/bin/env python3
"""Reproduce paired object-bootstrap confidence intervals for the v2.1 results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
ENGINES = ("TripoSR", "LGM", "SPAR3D", "TRELLIS")
DEFAULT_METRICS = (
    "chamfer_distance",
    "f_score_0.1",
    "f_score_0.2",
    "ssim",
    "psnr",
    "lpips",
    "latency_s",
    "total_latency_s",
    "vram_peak_gb",
)


def bootstrap_cis(frame: pd.DataFrame, metrics: tuple[str, ...], resamples: int, seed: int) -> dict:
    """Resample shared object IDs so every engine sees the same bootstrap object set."""
    objects = np.array(sorted(frame["sample_id"].unique()))
    by_engine = {
        engine: frame.loc[frame["engine"] == engine].set_index("sample_id").loc[objects]
        for engine in ENGINES
    }
    rng = np.random.default_rng(seed)
    distributions = {
        engine: {metric: np.empty(resamples, dtype=np.float64) for metric in metrics}
        for engine in ENGINES
    }
    for index in range(resamples):
        selected = rng.choice(objects, size=len(objects), replace=True)
        for engine, table in by_engine.items():
            resampled = table.loc[selected]
            for metric in metrics:
                distributions[engine][metric][index] = resampled[metric].mean()

    return {
        "protocol_version": "v2.1",
        "method": "paired percentile bootstrap over object IDs; identical resamples for all engines",
        "sample_id_count": int(len(objects)),
        "resamples": int(resamples),
        "seed": int(seed),
        "confidence_level": 0.95,
        "ddof": 1,
        "engines": {
            engine: {
                metric: {
                    "mean": float(by_engine[engine][metric].mean()),
                    "std": float(by_engine[engine][metric].std(ddof=1)),
                    "ci95": [
                        float(value)
                        for value in np.percentile(distributions[engine][metric], [2.5, 97.5])
                    ],
                }
                for metric in metrics
            }
            for engine in ENGINES
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", type=Path, default=REPO / "results/unified_results_4engines_100obj.csv"
    )
    parser.add_argument("--output", type=Path, default=REPO / "results/bootstrap_cis_4engines.json")
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--metrics", nargs="+", default=list(DEFAULT_METRICS))
    args = parser.parse_args()
    if args.resamples <= 0:
        parser.error("--resamples must be positive")

    frame = pd.read_csv(args.results)
    if len(frame) != 400 or any((frame["engine"] == engine).sum() != 100 for engine in ENGINES):
        parser.error("expected exactly 100 rows for each of the four engines")
    missing = [metric for metric in args.metrics if metric not in frame]
    if missing:
        parser.error(f"unknown metric columns: {missing}")

    report = bootstrap_cis(frame, tuple(args.metrics), args.resamples, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")
    for engine in ENGINES:
        ci = report["engines"][engine]["chamfer_distance"]["ci95"]
        print(f"{engine}: CD 95% CI [{ci[0]:.3f}, {ci[1]:.3f}]")


if __name__ == "__main__":
    main()
