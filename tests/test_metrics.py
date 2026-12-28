import math

import pytest
import torch

from quantscope import metrics as M


@pytest.fixture
def x() -> torch.Tensor:
    return torch.randn(64, 32, generator=torch.Generator().manual_seed(1))


def test_identical_tensors(x: torch.Tensor) -> None:
    assert M.nmse(x, x) == 0.0
    assert M.sqnr_db(x, x) == 200.0
    assert M.cosine_similarity(x, x) == pytest.approx(1.0)
    assert M.histogram_kl(x, x) == pytest.approx(0.0, abs=1e-9)
    assert M.softmax_kl(x, x) == pytest.approx(0.0, abs=1e-12)
    assert M.top1_agreement(x, x) == 1.0


def test_sqnr_of_known_noise(x: torch.Tensor) -> None:
    noisy = x + 0.1 * x  # error energy is exactly 1% of signal energy
    assert M.nmse(x, noisy) == pytest.approx(0.01, rel=1e-6)
    assert M.sqnr_db(x, noisy) == pytest.approx(20.0, rel=1e-6)


def test_sqnr_nmse_conversions() -> None:
    for db in (0.0, 10.0, 37.5):
        assert M.nmse_to_sqnr(M.sqnr_to_nmse(db)) == pytest.approx(db)
    assert M.nmse_to_sqnr(0.0) == 200.0


def test_cosine_sign_and_scale(x: torch.Tensor) -> None:
    assert M.cosine_similarity(x, -x) == pytest.approx(-1.0)
    assert M.cosine_similarity(x, 3 * x) == pytest.approx(1.0)


def test_shape_mismatch_raises(x: torch.Tensor) -> None:
    with pytest.raises(ValueError):
        M.nmse(x, x[:3])
    with pytest.raises(ValueError):
        M.softmax_kl(x, x[:3])
    with pytest.raises(ValueError):
        M.top1_agreement(x, x[:3])


def test_histogram_kl_detects_distribution_shift() -> None:
    g = torch.Generator().manual_seed(2)
    a = torch.randn(10_000, generator=g)
    b = torch.randn(10_000, generator=g)
    shifted = b + 2.0
    assert M.histogram_kl(a, b) < 0.05
    assert M.histogram_kl(a, shifted) > 1.0
    assert M.histogram_kl(torch.ones(5), torch.ones(5)) == 0.0


def test_softmax_kl_matches_closed_form() -> None:
    ref = torch.tensor([[0.0, 0.0]])
    test = torch.tensor([[math.log(3.0), 0.0]])  # q = [0.75, 0.25]
    expected = 0.5 * math.log(0.5 / 0.75) + 0.5 * math.log(0.5 / 0.25)
    assert M.softmax_kl(ref, test) == pytest.approx(expected)


def test_top1_agreement_partial() -> None:
    ref = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    test = torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    assert M.top1_agreement(ref, test) == 0.5


def test_kurtosis_reference_values() -> None:
    g = torch.Generator().manual_seed(3)
    assert M.kurtosis(torch.randn(200_000, generator=g)) == pytest.approx(3.0, abs=0.1)
    uniform = torch.rand(200_000, generator=g)
    assert M.kurtosis(uniform) == pytest.approx(1.8, abs=0.05)
    assert M.kurtosis(torch.ones(10)) == 0.0
    heavy = torch.distributions.StudentT(5.0).sample((200_000,))
    assert M.kurtosis(heavy) > 5.0


def test_outlier_ratio() -> None:
    g = torch.Generator().manual_seed(4)
    v = torch.randn(10_000, generator=g)
    base = M.outlier_ratio(v)
    v[0] = 100.0
    assert base < 2.0
    assert M.outlier_ratio(v) > 30.0
    assert M.outlier_ratio(torch.zeros(4)) == 0.0


def test_channel_outlier_ratio() -> None:
    g = torch.Generator().manual_seed(5)
    act = torch.randn(8, 16, 64, generator=g)
    assert M.channel_outlier_ratio(act, ch_axis=-1) < 2.0
    act[..., 7] *= 40
    assert M.channel_outlier_ratio(act, ch_axis=-1) > 20.0
    assert M.channel_absmax(act, -1).shape == (64,)


def test_weight_range_utilization() -> None:
    w = torch.ones(4, 8)
    assert M.weight_range_utilization(w) == pytest.approx(1.0)
    w[0] *= 100
    assert M.weight_range_utilization(w) == pytest.approx((1.0 + 3 * 0.01) / 4)
    assert M.weight_range_utilization(torch.zeros(3, 3)) == 1.0
