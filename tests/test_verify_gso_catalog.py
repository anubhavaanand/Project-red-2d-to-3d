"""Tests for gso_catalog.txt verification (DATA-12)."""

import json
from unittest.mock import MagicMock, patch

import scripts.verify_gso_catalog as mod


def _mock_hf_response(siblings):
    payload = {"siblings": siblings}
    raw = json.dumps(payload).encode("utf-8")
    mock_resp = MagicMock()
    mock_resp.read.return_value = raw
    mock_resp.status = 200
    mock_resp.__enter__ = lambda s: mock_resp
    mock_resp.__exit__ = lambda *a: None
    return mock_resp


@patch("scripts.verify_gso_catalog.urllib.request.urlopen")
def test_fetch_api_filters_zip_only(mock_urlopen):
    """fetch_api() should only return .zip siblings, stripped of .zip suffix."""
    siblings = [
        {"rfilename": "11pro_SL_TRX_FG.zip"},
        {"rfilename": "foo_bar_baz.zip"},
        {"rfilename": ".gitattributes"},  # non-zip, should be ignored
        {"rfilename": "README.md"},  # non-zip, should be ignored
        {"rfilename": "metadata.json"},  # non-zip
        {"rfilename": "another_id.zip"},  # valid
    ]
    mock_urlopen.return_value = _mock_hf_response(siblings)

    api_ids, digest, status = mod.fetch_api()

    assert status == 200
    assert api_ids == {"11pro_SL_TRX_FG", "foo_bar_baz", "another_id"}
    # digest is deterministic
    import hashlib

    expected_digest = hashlib.sha256(json.dumps({"siblings": siblings}).encode("utf-8")).hexdigest()
    assert digest == expected_digest


@patch("scripts.verify_gso_catalog.urllib.request.urlopen")
def test_fetch_api_empty_no_zip(mock_urlopen):
    """If no .zip siblings, api_ids should be empty set."""
    siblings = [
        {"rfilename": ".gitattributes"},
        {"rfilename": "README.md"},
    ]
    mock_urlopen.return_value = _mock_hf_response(siblings)

    api_ids, digest, status = mod.fetch_api()

    assert api_ids == set()
    assert status == 200


@patch("scripts.verify_gso_catalog.urllib.request.urlopen")
def test_fetch_api_missing_rfilename(mock_urlopen):
    """Siblings without rfilename should be ignored gracefully."""
    siblings = [
        {"rfilename": "valid_id.zip"},
        {},  # no rfilename
        {"rfilename": ""},  # empty
    ]
    mock_urlopen.return_value = _mock_hf_response(siblings)

    api_ids, digest, status = mod.fetch_api()

    assert api_ids == {"valid_id"}


def test_load_catalog_ids_skips_comments_and_blank(tmp_path):
    """load_catalog_ids() should skip blank lines and comments."""
    catalog = tmp_path / "catalog.txt"
    catalog.write_text("id1\n  \n# comment\nid2\n# another\nid3\n", encoding="utf-8")

    ids = mod.load_catalog_ids(catalog)

    assert ids == {"id1", "id2", "id3"}
