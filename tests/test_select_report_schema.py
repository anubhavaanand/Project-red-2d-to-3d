"""Tests for report schema validation in select_1000 (TOOL-15)."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import gso1000.select_1000 as mod  # noqa: E402


def _write(tmp_path: Path, payload) -> Path:
    p = tmp_path / "report.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    return p


class TestValidReport:
    def test_dict_with_objects_list_is_accepted(self, tmp_path):
        p = _write(tmp_path, {"objects": [{"id": "a", "ok": True}, {"id": "b", "ok": False}]})
        ok, meta, checked_at = mod.valid_ids_from_report(p)
        assert ok == {"a"}
        assert set(meta) == {"a", "b"}
        assert checked_at is None

    def test_missing_objects_key_yields_empty(self, tmp_path):
        p = _write(tmp_path, {"other": 1})
        ok, meta, _ = mod.valid_ids_from_report(p)
        assert ok == set()
        assert meta == {}

    def test_checked_at_is_returned(self, tmp_path):
        p = _write(tmp_path, {"objects": [], "checked_at": "2026-12-01T00:00:00Z"})
        _, _, checked_at = mod.valid_ids_from_report(p)
        assert checked_at == "2026-12-01T00:00:00Z"


class TestMalformedReport:
    def test_top_level_list_is_rejected(self, tmp_path):
        p = _write(tmp_path, [{"id": "a"}])
        with pytest.raises(SystemExit, match="not a JSON object"):
            mod.valid_ids_from_report(p)

    def test_objects_not_a_list_is_rejected(self, tmp_path):
        p = _write(tmp_path, {"objects": {"id": "a"}})
        with pytest.raises(SystemExit, match="not a list"):
            mod.valid_ids_from_report(p)

    def test_non_dict_entry_is_rejected(self, tmp_path):
        p = _write(tmp_path, {"objects": ["a"]})
        with pytest.raises(SystemExit, match="object #0 is not an object"):
            mod.valid_ids_from_report(p)

    def test_entry_without_id_is_rejected(self, tmp_path):
        p = _write(tmp_path, {"objects": [{"ok": True}]})
        with pytest.raises(SystemExit, match="no valid 'id'"):
            mod.valid_ids_from_report(p)
