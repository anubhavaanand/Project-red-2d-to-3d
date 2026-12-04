#!/usr/bin/env python3
"""Verify gso_catalog.txt against the live Hugging Face mirror.

Compares the set of object IDs in gso_catalog.txt against the sibling
list returned by the Hugging Face datasets API for
suvadityamuk/google-scanned-objects-raw, and prints a SHA-256 of the
raw API response so verification is reproducible.

Usage:
    python scripts/verify_gso_catalog.py [--store-hash]
    # with --store-hash writes .catalog_verify_hash.txt next to the catalog

Exit code 0 when the catalog is set-equal to the live mirror (sort
collation may differ); non-zero otherwise.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CATALOG = REPO / "gso_catalog.txt"
HASH_FILE = REPO / ".catalog_verify_hash.txt"
API_URL = "https://huggingface.co/api/datasets/suvadityamuk/google-scanned-objects-raw"


def load_catalog_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        ids.add(s)
    return ids


def fetch_api() -> tuple[set[str], str, int]:
    """Return (sibling ids, sha256 of raw response, http status)."""
    with urllib.request.urlopen(API_URL, timeout=60) as resp:  # noqa: S310
        raw = resp.read()
        status = resp.status
    payload = json.loads(raw.decode("utf-8"))
    siblings = payload.get("siblings", [])
    # HF siblings are .zip files plus repo metadata files (.gitattributes, README.md).
    # gso_catalog.txt stores bare object IDs (e.g. "11pro_SL_TRX_FG").
    # Filter to .zip files and strip the .zip suffix.
    ids = {
        s.get("rfilename", "").removesuffix(".zip")
        for s in siblings
        if s.get("rfilename", "").endswith(".zip")
    }
    digest = hashlib.sha256(raw).hexdigest()
    return ids, digest, status


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--store-hash",
        action="store_true",
        help="write the API response SHA-256 to .catalog_verify_hash.txt",
    )
    args = ap.parse_args()

    catalog_ids = load_catalog_ids(CATALOG)
    try:
        api_ids, digest, status = fetch_api()
    except (urllib.error.URLError, json.JSONDecodeError, OSError) as exc:
        print(f"[verify] ERROR: could not query HF API: {exc}")
        return 1

    if args.store_hash:
        HASH_FILE.write_text(digest + "\n", encoding="utf-8")
        print(f"[verify] stored API response hash -> {HASH_FILE}")

    missing_from_catalog = sorted(api_ids - catalog_ids)
    missing_from_api = sorted(catalog_ids - api_ids)

    print(f"[verify] HF API status: {status}")
    print(f"[verify] API response SHA-256: {digest}")
    print(f"[verify] catalog ids: {len(catalog_ids)}; api siblings: {len(api_ids)}")

    if missing_from_catalog:
        print(f"[verify] {len(missing_from_catalog)} id(s) in API but not in catalog:")
        for i in missing_from_catalog[:10]:
            print(f"  + {i}")
    if missing_from_api:
        print(f"[verify] {len(missing_from_api)} id(s) in catalog but not in API:")
        for i in missing_from_api[:10]:
            print(f"  - {i}")

    ok = not missing_from_catalog and not missing_from_api
    print(
        "[verify] "
        + (
            "OK: catalog is set-equal to the live mirror."
            if ok
            else "MISMATCH: catalog differs from the live mirror."
        )
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
