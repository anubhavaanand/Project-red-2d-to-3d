"""Tests for the paper-aligned, stratified GSO v2 manifests (DATA-14 / #389)."""

import json
from pathlib import Path

from src.data.object_ids import load_object_ids

REPO = Path(__file__).parent.parent
MANIFEST_V2 = REPO / "datasets" / "gso_eval_v2_clean.json"
SMOKE_V2 = REPO / "datasets" / "gso_smoke_v2.json"
CATALOG = REPO / "gso_catalog.txt"

VALID_REGIMES = {
    "core_clean",
    "stress_concave_thin",
    "stress_specular_metallic",
    "stress_white_albedo",
}


class TestCleanManifestV2:
    def test_valid_json_and_counts(self):
        data = json.loads(MANIFEST_V2.read_text())
        ids = data["object_ids"]
        assert isinstance(ids, list) and len(ids) == 100
        assert data["count"] == len(ids)
        assert len(set(ids)) == len(ids)
        assert sum(data["regime_counts"].values()) == len(ids)

    def test_all_ids_in_gso_catalog(self):
        data = json.loads(MANIFEST_V2.read_text())
        catalog = set(load_object_ids(CATALOG))
        missing = [oid for oid in data["object_ids"] if oid not in catalog]
        assert not missing, f"IDs missing from gso_catalog.txt: {missing}"

    def test_excluded_v1_objects_not_present(self):
        data = json.loads(MANIFEST_V2.read_text())
        excluded = set(data["excluded_from_v1"].keys())
        overlap = excluded & set(data["object_ids"])
        assert not overlap, f"Excluded objects present in v2 manifest: {overlap}"

    def test_every_object_has_valid_regime(self):
        data = json.loads(MANIFEST_V2.read_text())
        regimes = data["regimes"]
        assert set(regimes.keys()) == set(data["object_ids"])
        assert set(regimes.values()).issubset(VALID_REGIMES)


class TestSmokeManifestV2:
    def test_smoke_subset_and_regimes(self):
        v2 = json.loads(MANIFEST_V2.read_text())
        smoke = json.loads(SMOKE_V2.read_text())
        ids = smoke["object_ids"]
        assert smoke["count"] == len(ids) == 6
        assert len(set(ids)) == 6
        assert set(ids).issubset(set(v2["object_ids"]))
        # Must cover core_clean plus all three stress regimes
        assert set(smoke["regimes"].values()) == VALID_REGIMES
