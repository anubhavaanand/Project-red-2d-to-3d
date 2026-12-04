#!/usr/bin/env python3
"""Deterministic 1000-object GSO manifest builder.

Pool:      gso_catalog.txt (1046 objects, verified == live HF mirror 2026-10-22)
Forced:    handpicked.txt (100 objects; contains all of CANONICAL_10_GSO)
Fill:      random.Random(42) sample of the remaining valid pool
Gate:      optional validation report (kernel K0); objects absent or ok=false are excluded

Modes:
  dry-run (default, no --validation-report): assumes the whole pool validates;
          emits a PREVIEW manifest + the sampling drop-list.
  final   (--validation-report report.json): emits the run manifest.

Stdlib only; runs locally and on Kaggle.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

# DATA-01: use the shared object-id parser rather than a local variant.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.object_ids import load_object_ids  # noqa: E402

SEED = 42
TARGET = 1000
MIRROR = "suvadityamuk/google-scanned-objects-raw"

# Ground truth from kaggle/kernel_batch1_triposr_lgm.ipynb (verified subset of handpicked.txt)
CANONICAL_10_GSO = [
    "ASICS_GELLinksmaster_WhiteCoffeeSand",
    "3D_Dollhouse_Happy_Brother",
    "3D_Dollhouse_Sofa",
    "Bradshaw_International_11642_7_Qt_MP_Plastic_Bowl",
    "Android_Figure_Panda",
    "Animal_Planet_Foam_2Headed_Dragon",
    "Black_and_Decker_TR3500SD_2Slice_Toaster",
    "Down_To_Earth_Orchid_Pot_Ceramic_Red",
    "Dog",
    "Dino_3",
]


def load_pool(catalog_path: Path) -> list[str]:
    ids: list[str] = []
    seen: set[str] = set()
    for line in catalog_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s in seen:
            raise SystemExit(f"[selector] duplicate id in catalog: {s}")
        seen.add(s)
        ids.append(s)
    return ids


def load_forced(handpicked_path: Path, pool: set[str]) -> list[str]:
    hp = load_object_ids(handpicked_path)
    missing = [h for h in hp if h not in pool]
    if missing:
        raise SystemExit(f"[selector] handpicked objects absent from pool: {missing}")
    missing_canon = [c for c in CANONICAL_10_GSO if c not in hp]
    if missing_canon:
        raise SystemExit(f"[selector] CANONICAL_10 entries absent from handpicked: {missing_canon}")
    return hp


def valid_ids_from_report(report_path: Path) -> tuple[set[str], dict[str, dict], str | None]:
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    # TOOL-15: rep.get("objects", []) assumed a dict; a list (or any non-dict)
    # raised a cryptic AttributeError, and non-dict entries failed the same way.
    if not isinstance(rep, dict):
        raise SystemExit(f"[selector] report {report_path} is not a JSON object")
    objects = rep.get("objects", [])
    if not isinstance(objects, list):
        raise SystemExit(f"[selector] report {report_path} field 'objects' is not a list")
    ok: set[str] = set()
    meta: dict[str, dict] = {}
    for i, o in enumerate(objects):
        if not isinstance(o, dict):
            raise SystemExit(f"[selector] report {report_path} object #{i} is not an object")
        oid = o.get("id")
        if not isinstance(oid, str) or not oid:
            raise SystemExit(f"[selector] report {report_path} object #{i} has no valid 'id'")
        meta[oid] = o
        if o.get("ok") is True:
            ok.add(oid)
    return ok, meta, rep.get("checked_at")


def select(
    pool: list[str], valid: set[str], forced: list[str], seed: int
) -> tuple[list[str], dict]:
    forced_valid = sorted(f for f in forced if f in valid)
    forced_dropped = sorted(f for f in forced if f not in valid)
    remaining = sorted(set(valid) - set(forced_valid))
    fill_n = TARGET - len(forced_valid)

    if fill_n <= 0:
        # TOOL-16: slicing to TARGET silently dropped forced objects. Keep the
        # overflow visible instead of losing it without a trace.
        ordered_forced = sorted(forced_valid)
        manifest = ordered_forced[:TARGET]
        forced_overflow = ordered_forced[TARGET:]
        if forced_overflow:
            print(
                f"[select] WARNING: {len(forced_overflow)} forced object(s) exceed "
                f"TARGET={TARGET} and were dropped: {forced_overflow[:10]}"
                + (" ..." if len(forced_overflow) > 10 else "")
            )
        fill: list[str] = []
        dropped_sampling: list[str] = []
    elif len(remaining) >= fill_n:
        rng = random.Random(seed)
        fill = sorted(rng.sample(remaining, fill_n))
        dropped_sampling = sorted(set(remaining) - set(fill))
        forced_overflow: list[str] = []
        manifest = sorted(set(forced_valid) | set(fill))
    else:
        fill = remaining  # valid pool smaller than target: take everything
        dropped_sampling = []
        forced_overflow: list[str] = []
        manifest = sorted(set(forced_valid) | set(fill))

    stats = {
        "pool": len(pool),
        "validated_ok": len(valid),
        "forced_valid": len(forced_valid),
        "fill": len(fill),
        "final": len(manifest),
        "dropped_validation": len(pool) - len(valid),
        "dropped_sampling": len(dropped_sampling),
        "forced_dropped_invalid": len(forced_dropped),
        "forced_overflow": len(forced_overflow),
    }
    extras = {
        "forced_dropped_ids": forced_dropped,
        "dropped_sampling_ids": dropped_sampling,
        "forced_overflow_ids": forced_overflow,
    }
    return manifest, stats, extras


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    here = Path(__file__).resolve().parent
    repo = here.parent
    ap.add_argument("--catalog", type=Path, default=repo / "gso_catalog.txt")
    ap.add_argument("--handpicked", type=Path, default=repo / "handpicked.txt")
    ap.add_argument(
        "--validation-report",
        type=Path,
        default=None,
        help="validation_report.json from kernel K0; omit for dry-run preview",
    )
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    pool = load_pool(args.catalog)
    forced = load_forced(args.handpicked, set(pool))

    if args.validation_report:
        valid, meta, checked_at = valid_ids_from_report(args.validation_report)
        uncovered = [p for p in pool if p not in meta]
        mode = "final"
        default_out = here / "manifest_1000.json"
    else:
        valid, meta, uncovered = set(pool), {}, []
        checked_at = None
        mode = "preview"
        default_out = here / "manifest_1000.preview.json"

    manifest, stats, extras = select(pool, valid, forced, args.seed)

    out = args.out or default_out
    doc = {
        "schema": "gso1000-manifest/v1",
        "mode": mode,
        "source": MIRROR,
        "seed": args.seed,
        "target": TARGET,
        "selection_rule": (
            "forced=handpicked_100 (incl. CANONICAL_10) if valid; "
            f"fill=Random({args.seed}) sample of remaining valid"
        ),
        "counts": stats,
        "object_ids": manifest,
        # DATA-08: catalog_verified_date is a checked fact, not a constant.
        # In final mode it comes from the validation report's checked_at;
        # in preview mode no validation happened, so omit it entirely.
        **({"catalog_verified_date": checked_at} if checked_at else {}),
        # DATA-03: a preview is a dry run. counts.validated_ok equals the pool
        # size because nothing was validated, which reads like a real result.
        # Say so in the artefact itself.
        "warnings": (
            [
                "PREVIEW: no validation report was supplied, so every pool "
                "object is assumed valid (counts.validated_ok == counts.pool). "
                "Do not consume this manifest without running validation."
            ]
            if mode == "preview"
            else []
        ),
        **extras,
    }
    if mode == "final":
        doc["validation_report"] = str(args.validation_report)
        doc["validation_uncovered_ids"] = uncovered  # absent from report -> excluded
    out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

    print(
        f"[selector] mode={mode} pool={stats['pool']} valid={stats['validated_ok']} "
        f"forced={stats['forced_valid']} fill={stats['fill']} final={stats['final']}"
    )
    if extras["forced_dropped_ids"]:
        print(f"[selector] forced dropped (failed validation): {extras['forced_dropped_ids']}")
    print(f"[selector] wrote {out} ({len(manifest)} objects)")
    if mode == "preview":
        print(
            "[selector] PREVIEW ONLY - assumes whole pool validates; "
            "run kernel K0 and re-run with --validation-report for the final manifest"
        )


if __name__ == "__main__":
    main()
