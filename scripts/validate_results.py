#!/usr/bin/env python3
"""Validate a results CSV against the benchmark's publication contract.

DATA-10: nothing checked row counts, engine names or required columns before
publication, so a partial run could be merged and published as complete.

Usage:
    python scripts/validate_results.py [path/to/results.csv]

Exits non-zero on any violation, so it can gate CI or a release.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = [
    "engine",
    "sample_id",
    "latency_s",
    "vram_peak_gb",
    "chamfer_distance",
    "f_score_0.1",
    "f_score_0.2",
    "f_score_0.5",
    "psnr",
    "lpips",
]

EXPECTED_ENGINES = {"TripoSR", "LGM", "TRELLIS", "SPAR3D"}
EXPECTED_ROWS = 400
# key metric columns that must not be NaN in a complete run
KEY_METRICS = ["chamfer_distance", "f_score_0.1", "f_score_0.2", "psnr"]


def _manifest_count(manifest_path: str | Path) -> int:
    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if isinstance(data.get("count"), int):
        return int(data["count"])
    ids = data.get("object_ids")
    if isinstance(ids, list):
        return len(ids)
    raise ValueError(f"Manifest {manifest_path} has neither integer count nor object_ids list")


def validate(
    df: pd.DataFrame,
    *,
    expect_complete: bool = True,
    engines: set[str] | list[str] | tuple[str, ...] | None = None,
    expected_per_engine: int | None = None,
    geometry_only: bool = False,
) -> list[str]:
    """Return a list of contract violations (empty means valid)."""
    problems: list[str] = []

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        problems.append(f"missing required columns: {missing}")
        return problems  # nothing else can be checked reliably

    expected_engines = set(engines) if engines is not None else set(EXPECTED_ENGINES)
    if expected_per_engine is not None:
        per_engine = int(expected_per_engine)
        expected_rows = per_engine * len(expected_engines)
    else:
        expected_rows = (
            EXPECTED_ROWS
            if expected_engines == EXPECTED_ENGINES
            else (EXPECTED_ROWS // len(EXPECTED_ENGINES)) * len(expected_engines)
        )
        per_engine = expected_rows // len(expected_engines) if expected_engines else 0

    if expect_complete:
        if len(df) != expected_rows:
            problems.append(f"expected {expected_rows} rows, found {len(df)}")

        found = set(df["engine"].unique())
        if found != expected_engines:
            problems.append(f"expected engines {sorted(expected_engines)}, found {sorted(found)}")

        for engine, count in df["engine"].value_counts().items():
            if count != per_engine:
                problems.append(f"engine {engine} has {count} rows, expected {per_engine}")

        key_cols = ["chamfer_distance", "f_score_0.1", "f_score_0.2"]
        if not geometry_only:
            key_cols.append("psnr")
        for col in key_cols:
            n_nan = int(df[col].isna().sum())
            if n_nan:
                problems.append(f"{n_nan} NaN value(s) in {col}")

        if geometry_only:
            for col in ("psnr", "lpips"):
                if df[col].notna().any():
                    problems.append(f"geometry-only run must not report non-NaN {col}")

    dupes = df.duplicated(subset=["engine", "sample_id"]).sum()
    if dupes:
        problems.append(f"{dupes} duplicate (engine, sample_id) row(s)")

    return problems


def _load_results_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return pd.DataFrame(payload)
    return pd.read_csv(path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", default="results/unified_results_4engines_100obj.csv")
    parser.add_argument(
        "--partial",
        action="store_true",
        help="skip row-count/engine/NaN checks (for an intentionally incomplete run)",
    )
    parser.add_argument(
        "--engine",
        action="append",
        dest="engines",
        help="expected engine name (repeatable; defaults to all 4 engines)",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="dataset manifest JSON whose count overrides expected rows per engine",
    )
    parser.add_argument(
        "--geometry-only",
        action="store_true",
        help="validate geometry-only track (psnr/lpips expected NaN)",
    )
    args = parser.parse_args(argv)

    path = Path(args.csv)
    if not path.exists():
        print(f"FAIL: {path} not found")
        return 2

    df = _load_results_table(path)
    expected_per_engine = _manifest_count(args.manifest) if args.manifest is not None else None
    problems = validate(
        df,
        expect_complete=not args.partial,
        engines=args.engines,
        expected_per_engine=expected_per_engine,
        geometry_only=bool(args.geometry_only),
    )

    if problems:
        print(f"FAIL: {path}")
        for p in problems:
            print(f"  - {p}")
        return 1

    print(f"PASS: {path} ({len(df)} rows, {df['engine'].nunique()} engines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
