"""Tests for _to_lpips_tensor normalization (EVAL-08)."""

import pytest

torch = pytest.importorskip("torch")

from src.evaluation.psnr_lpips import _to_lpips_tensor  # noqa: E402


class TestTensorInputNormalization:
    def test_tensor_in_range_0_1_gets_mapped_to_minus_one_one(self):
        t = torch.tensor([[[[0.0, 0.5, 1.0]]]], dtype=torch.float32)
        out = _to_lpips_tensor(t)
        assert float(out.min()) == pytest.approx(-1.0)
        assert float(out.max()) == pytest.approx(1.0)

    def test_tensor_already_in_minus_one_one_is_not_rescaled(self):
        t = torch.tensor([[[[-1.0, 0.0, 1.0]]]], dtype=torch.float32)
        out = _to_lpips_tensor(t)
        assert float(out.min()) == pytest.approx(-1.0)
        assert float(out.max()) == pytest.approx(1.0)

    def test_tensor_in_0_255_is_scaled_down(self):
        t = torch.tensor([[[[0.0, 127.5, 255.0]]]], dtype=torch.float32)
        out = _to_lpips_tensor(t)
        assert float(out.min()) == pytest.approx(-1.0)
        assert float(out.max()) == pytest.approx(1.0)
