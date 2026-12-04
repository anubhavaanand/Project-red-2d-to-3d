"""Known-value tests for the evaluation metrics (CLEAN-02).

These pin the *sign*, *scale* and *threshold* conventions of Chamfer Distance,
F-Score, PSNR and LPIPS with analytically computable cases, so a sign flip or a
threshold change cannot silently alter the published numbers.
"""

import numpy as np
import pytest

from src.evaluation.chamfer_distance import compute_chamfer_distance
from src.evaluation.f_score import compute_f_score
from src.evaluation.metrics import normalize_point_cloud
from src.evaluation.psnr_lpips import PSNR_CAP_DB, compute_psnr


def _cube(n: int = 5, side: float = 1.0, offset: np.ndarray | None = None) -> np.ndarray:
    """A regular grid of points filling a cube of the given side length."""
    axis = np.linspace(-side / 2, side / 2, n)
    g = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    if offset is not None:
        g = g + np.asarray(offset, dtype=np.float32)
    return g.astype(np.float32)


# ---------------------------------------------------------------------------
# Chamfer Distance
# ---------------------------------------------------------------------------
class TestChamferKnownValues:
    def test_identical_clouds_are_zero(self):
        pc = _cube()
        assert compute_chamfer_distance(pc, pc) == pytest.approx(0.0, abs=1e-6)

    def test_single_point_translation_is_exact(self):
        """With one point each, both directed nearest-neighbour distances are
        exactly the offset, so CD = 2d and squared CD = 2d^2. This pins the
        factor-of-two convention (sum of both directions, not the mean)."""
        d = 0.25
        a = np.zeros((1, 3), dtype=np.float32)
        b = np.array([[d, 0.0, 0.0]], dtype=np.float32)
        assert compute_chamfer_distance(a, b) == pytest.approx(2 * d, abs=1e-6)
        assert compute_chamfer_distance(a, b, squared=True) == pytest.approx(2 * d**2, abs=1e-6)

    def test_translation_of_a_dense_grid_is_below_twice_the_offset(self):
        """A dense cloud has neighbours in the shifted copy, so CD < 2d; this
        guards the upper bound without assuming an exact value."""
        pc = _cube(n=9)
        d = 0.25
        shifted = pc + np.array([d, 0.0, 0.0], dtype=np.float32)
        cd = compute_chamfer_distance(pc, shifted)
        assert 0.0 < cd < 2 * d

    def test_squared_variant_is_never_negative(self):
        pc = _cube(n=5)
        other = _cube(n=4, side=2.0, offset=(0.1, 0.2, 0.3))
        assert compute_chamfer_distance(pc, other, squared=True) >= 0.0

    def test_is_symmetric(self):
        a = _cube(n=4)
        b = _cube(n=4, offset=(0.3, 0.1, -0.2))
        assert compute_chamfer_distance(a, b) == pytest.approx(
            compute_chamfer_distance(b, a), rel=1e-6
        )

    def test_non_negative(self):
        a = _cube(n=4)
        b = _cube(n=3, side=2.0)
        assert compute_chamfer_distance(a, b) >= 0.0

    def test_empty_cloud_raises(self):
        pc = _cube(n=3)
        with pytest.raises(ValueError, match="empty cloud"):
            compute_chamfer_distance(pc, np.zeros((0, 3), dtype=np.float32))


# ---------------------------------------------------------------------------
# F-Score
# ---------------------------------------------------------------------------
class TestFScoreKnownValues:
    THRESHOLDS = (0.1, 0.2, 0.5)

    def test_identical_clouds_are_perfect(self):
        pc = _cube(n=5)
        res = compute_f_score(pc, pc)
        for th in self.THRESHOLDS:
            assert res[f"f_score_{th}"] == pytest.approx(1.0, abs=1e-6)

    def test_far_apart_clouds_score_zero(self):
        a = _cube(n=5)
        b = _cube(n=5, offset=(10.0, 0.0, 0.0))
        res = compute_f_score(a, b)
        for th in self.THRESHOLDS:
            assert res[f"f_score_{th}"] == pytest.approx(0.0, abs=1e-6)

    def test_keys_match_thresholds(self):
        res = compute_f_score(_cube(n=3), _cube(n=3), thresholds=(0.1, 0.5))
        assert set(res) == {"f_score_0.1", "f_score_0.5"}

    def test_is_symmetric(self):
        a = _cube(n=4)
        b = _cube(n=4, offset=(0.05, 0.0, 0.0))
        ra = compute_f_score(a, b)
        rb = compute_f_score(b, a)
        for k in ra:
            assert ra[k] == pytest.approx(rb[k], rel=1e-6)

    def test_monotone_in_threshold(self):
        """A looser threshold can only accept more points, so F-Score rises."""
        a = _cube(n=5)
        b = _cube(n=5, offset=(0.12, 0.0, 0.0))
        res = compute_f_score(a, b)
        assert res["f_score_0.1"] <= res["f_score_0.2"] <= res["f_score_0.5"]

    def test_bounded_in_unit_interval(self):
        a = _cube(n=4)
        b = _cube(n=4, offset=(0.07, 0.03, 0.0))
        for v in compute_f_score(a, b).values():
            assert 0.0 <= v <= 1.0


# ---------------------------------------------------------------------------
# PSNR
# ---------------------------------------------------------------------------
class TestPSNRKnownValues:
    def test_identical_is_the_cap(self):
        img = np.zeros((16, 16, 3), dtype=np.uint8)
        assert compute_psnr(img, img) == PSNR_CAP_DB

    def test_constant_offset_matches_the_closed_form(self):
        """PSNR = 20*log10(255 / RMSE); a constant offset of k has RMSE = k."""
        a = np.zeros((8, 8, 3), dtype=np.uint8)
        for k in (1, 5, 20):
            b = np.full_like(a, k)
            expected = 20.0 * np.log10(255.0 / k)
            assert compute_psnr(a, b) == pytest.approx(expected, rel=1e-6)

    def test_larger_error_is_lower_psnr(self):
        a = np.zeros((8, 8, 3), dtype=np.uint8)
        lo = compute_psnr(a, np.full_like(a, 2))
        hi = compute_psnr(a, np.full_like(a, 40))
        assert hi < lo

    def test_alpha_channel_is_ignored(self):
        rgb = np.full((8, 8, 3), 10, dtype=np.uint8)
        a = np.dstack([rgb, np.zeros((8, 8), dtype=np.uint8)])
        b = np.dstack([rgb, np.full((8, 8), 255, dtype=np.uint8)])
        assert compute_psnr(a, b) == PSNR_CAP_DB


# ---------------------------------------------------------------------------
# LPIPS (structural expectations; the VGG net is not needed for these)
# ---------------------------------------------------------------------------
class TestLPIPSKnownValues:
    def test_import_surface(self):
        from src.evaluation.psnr_lpips import compute_lpips

        assert callable(compute_lpips)


# ---------------------------------------------------------------------------
# normalize_point_cloud
# ---------------------------------------------------------------------------
class TestNormalizePointCloud:
    def test_empty_passthrough(self):
        out = normalize_point_cloud(np.zeros((0, 3), dtype=np.float32))
        assert out.shape == (0, 3)

    def test_centers_at_origin(self):
        pc = _cube(n=5, offset=(3.0, -2.0, 7.0))
        out = normalize_point_cloud(pc)
        assert np.allclose(out.mean(axis=0), 0.0, atol=1e-5)

    def test_unit_sphere_scale(self):
        """The 99.5th-percentile radius maps to ~1.0."""
        rng = np.random.default_rng(0)
        pc = rng.normal(size=(2000, 3)).astype(np.float32)
        out = normalize_point_cloud(pc)
        radii = np.linalg.norm(out, axis=1)
        assert np.percentile(radii, 99.5) == pytest.approx(1.0, rel=1e-3)

    def test_degenerate_cloud_does_not_divide_by_zero(self):
        pc = np.zeros((10, 3), dtype=np.float32)
        out = normalize_point_cloud(pc)
        assert np.all(np.isfinite(out))
