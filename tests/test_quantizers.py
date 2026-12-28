import math

import pytest
import torch

from quantscope.quantizers import (
    QuantSpec,
    calibrate,
    compute_qparams,
    divide_input_channels,
    fake_quantize,
    levels_used,
    observe_range,
    parse_bits,
    qrange,
    quantize_tensor,
    scale_weight_in_channels,
    smoothquant_scales,
    spec_with,
    weight_in_channel_absmax,
)


@pytest.fixture
def gen() -> torch.Generator:
    return torch.Generator().manual_seed(0)


def sqnr(x: torch.Tensor, y: torch.Tensor) -> float:
    return 10 * math.log10(float(x.pow(2).sum() / (x - y).pow(2).sum().clamp(min=1e-30)))


@pytest.mark.parametrize(
    ("bits", "symmetric", "expected"),
    [(8, True, (-127, 127)), (8, False, (0, 255)), (4, True, (-7, 7)), (2, True, (-1, 1))],
)
def test_qrange(bits: int, symmetric: bool, expected: tuple[int, int]) -> None:
    assert qrange(bits, symmetric) == expected


def test_spec_validation() -> None:
    with pytest.raises(ValueError):
        QuantSpec(bits=9)
    with pytest.raises(ValueError):
        QuantSpec(observer="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        QuantSpec(percentile=10.0)
    with pytest.raises(ValueError):
        QuantSpec(granularity="per_row")  # type: ignore[arg-type]


def test_spec_roundtrip_and_label() -> None:
    spec = QuantSpec(bits=4, granularity="per_channel", symmetric=False, observer="mse")
    assert QuantSpec.from_dict(spec.to_dict()) == spec
    assert spec.label == "INT4-pc-asym-mse"
    assert QuantSpec(bits=16).label == "FP16"
    assert QuantSpec(bits=32).label == "FP32"
    assert spec_with(spec, bits=8).bits == 8


@pytest.mark.parametrize("bits", [2, 3, 4, 6, 8])
@pytest.mark.parametrize("symmetric", [True, False])
def test_error_bounded_by_half_step(gen: torch.Generator, bits: int, symmetric: bool) -> None:
    x = torch.randn(4096, generator=gen)
    qp = calibrate(x, QuantSpec(bits=bits, symmetric=symmetric))
    assert qp.scale is not None
    err = (qp.apply(x) - x).abs().max()
    assert float(err) <= float(qp.scale) / 2 + 1e-6


def test_zero_exactly_representable_asymmetric() -> None:
    x = torch.tensor([0.3, 1.7, 2.9, 0.0])
    xq = quantize_tensor(x, QuantSpec(bits=4, symmetric=False), ch_axis=None)
    assert float(xq[-1]) == 0.0


def test_idempotent(gen: torch.Generator) -> None:
    x = torch.randn(1000, generator=gen)
    qp = calibrate(x, QuantSpec(bits=4))
    once = qp.apply(x)
    assert torch.equal(qp.apply(once), once)


def test_number_of_levels(gen: torch.Generator) -> None:
    x = torch.randn(100_000, generator=gen)
    xq = quantize_tensor(x, QuantSpec(bits=3), ch_axis=None)
    assert torch.unique(xq).numel() <= 7


def test_error_decreases_with_bits(gen: torch.Generator) -> None:
    x = torch.randn(64, 256, generator=gen)
    errs = [float((quantize_tensor(x, QuantSpec(bits=b)) - x).pow(2).mean()) for b in (2, 4, 6, 8)]
    assert errs == sorted(errs, reverse=True)
    # roughly 6 dB per bit
    s4 = sqnr(x, quantize_tensor(x, QuantSpec(bits=4)))
    s8 = sqnr(x, quantize_tensor(x, QuantSpec(bits=8)))
    assert 20 < s8 - s4 < 28


def test_per_channel_beats_per_tensor_on_skewed_channels(gen: torch.Generator) -> None:
    w = torch.randn(32, 64, generator=gen) * torch.logspace(-2, 1, 32).unsqueeze(1)
    pt = quantize_tensor(w, QuantSpec(bits=4, granularity="per_tensor"))
    pc = quantize_tensor(w, QuantSpec(bits=4, granularity="per_channel"), ch_axis=0)
    assert sqnr(w, pc) > sqnr(w, pt) + 5
    # small-magnitude channels are wiped out by a shared per-tensor scale
    assert sqnr(w[:8], pc[:8]) > sqnr(w[:8], pt[:8]) + 15


def test_per_channel_qparams_shape(gen: torch.Generator) -> None:
    w = torch.randn(16, 8, 3, 3, generator=gen)
    qp = calibrate(w, QuantSpec(bits=8, granularity="per_channel"), ch_axis=0)
    assert qp.scale is not None and qp.scale.shape == (16,)
    assert qp.apply(w).shape == w.shape


def test_per_channel_without_axis_falls_back_to_per_tensor(gen: torch.Generator) -> None:
    x = torch.randn(10, 10, generator=gen)
    qp = calibrate(x, QuantSpec(bits=8, granularity="per_channel"), ch_axis=None)
    assert qp.scale is not None and qp.scale.numel() == 1


def test_percentile_clips_outliers(gen: torch.Generator) -> None:
    x = torch.randn(20_000, generator=gen)
    x[0] = 200.0
    _lo_mm, hi_mm = observe_range(x, QuantSpec(observer="minmax"))
    lo_p, hi_p = observe_range(x, QuantSpec(observer="percentile", percentile=99.9))
    assert float(hi_mm) == pytest.approx(200.0)
    assert float(hi_p) < 5.0
    assert float(lo_p) == -float(hi_p)
    # percentile calibration gives much better SQNR on the bulk of the data
    bulk = x[1:]
    pct = calibrate(x, QuantSpec(bits=8, observer="percentile")).apply(bulk)
    mm = calibrate(x, QuantSpec(bits=8, observer="minmax")).apply(bulk)
    assert sqnr(bulk, pct) > sqnr(bulk, mm)


def test_asymmetric_percentile_uses_both_tails(gen: torch.Generator) -> None:
    x = torch.rand(10_000, generator=gen) * 4 + 1
    lo, hi = observe_range(x, QuantSpec(observer="percentile", symmetric=False, percentile=99.0))
    assert 1.0 < float(lo) < 1.2 and 4.8 < float(hi) < 5.0


def test_mse_observer_not_worse_than_minmax(gen: torch.Generator) -> None:
    w = torch.distributions.StudentT(3.0).sample((64, 128))
    for bits in (3, 4):
        mm = quantize_tensor(w, QuantSpec(bits=bits, granularity="per_channel"))
        mse = quantize_tensor(w, QuantSpec(bits=bits, granularity="per_channel", observer="mse"))
        assert (w - mse).pow(2).mean() <= (w - mm).pow(2).mean() + 1e-9


def test_float_passthrough(gen: torch.Generator) -> None:
    x = torch.randn(256, generator=gen)
    assert torch.equal(calibrate(x, QuantSpec(bits=32)).apply(x), x)
    fp16 = calibrate(x, QuantSpec(bits=16)).apply(x)
    bf16 = calibrate(x, QuantSpec(bits=16, float_format="bf16")).apply(x)
    assert fp16.dtype == torch.float32
    assert sqnr(x, fp16) > 60 and sqnr(x, bf16) > 40
    assert sqnr(x, fp16) > sqnr(x, bf16)


def test_compute_qparams_rejects_float() -> None:
    with pytest.raises(ValueError):
        compute_qparams(torch.tensor(-1.0), torch.tensor(1.0), QuantSpec(bits=16))


def test_constant_tensor_is_safe() -> None:
    x = torch.zeros(10)
    xq = quantize_tensor(x, QuantSpec(bits=4), ch_axis=None)
    assert torch.isfinite(xq).all() and torch.equal(xq, x)


def test_fake_quantize_clamps() -> None:
    x = torch.tensor([-10.0, 0.0, 10.0])
    out = fake_quantize(x, torch.tensor(1.0), torch.tensor(0.0), -7, 7)
    assert out.tolist() == [-7.0, 0.0, 7.0]


def test_levels_used(gen: torch.Generator) -> None:
    x = torch.randn(50_000, generator=gen)
    qp = calibrate(x, QuantSpec(bits=4))
    assert levels_used(x, qp) == pytest.approx(1.0)
    x2 = x.clone()
    x2[0] = 1000.0  # one outlier wastes the grid
    qp2 = calibrate(x2, QuantSpec(bits=8))
    assert levels_used(x2, qp2) < 0.1
    assert levels_used(x, calibrate(x, QuantSpec(bits=16))) == 1.0


def test_weight_in_channel_absmax() -> None:
    w = torch.zeros(3, 4, 2, 2)
    w[1, 2, 0, 1] = -5.0
    out = weight_in_channel_absmax(w)
    assert out.tolist() == [0.0, 0.0, 5.0, 0.0]
    with pytest.raises(ValueError):
        weight_in_channel_absmax(torch.ones(3))


@pytest.mark.parametrize("alpha", [0.0, 0.5, 0.85, 1.0])
def test_smoothquant_is_exact_in_float(gen: torch.Generator, alpha: float) -> None:
    lin = torch.nn.Linear(16, 8)
    x = torch.randn(32, 16, generator=gen)
    x[:, 3] *= 50
    s = smoothquant_scales(x.abs().amax(dim=0), lin.weight, alpha)
    y_ref = lin(x)
    y = torch.nn.functional.linear(
        divide_input_channels(x, s, ch_axis=-1), scale_weight_in_channels(lin.weight, s), lin.bias
    )
    torch.testing.assert_close(y, y_ref, rtol=1e-4, atol=1e-4)


def test_smoothquant_flattens_activation_outliers(gen: torch.Generator) -> None:
    w = torch.randn(64, 64, generator=gen) * 0.1
    x = torch.randn(256, 64, generator=gen)
    x[:, :2] *= 80
    a_max = x.abs().amax(dim=0)
    s = smoothquant_scales(a_max, w, 0.5)
    smoothed = divide_input_channels(x, s, ch_axis=-1).abs().amax(dim=0)
    assert float(smoothed.max() / smoothed.median()) < float(a_max.max() / a_max.median()) / 5


def test_smoothquant_validates() -> None:
    with pytest.raises(ValueError):
        smoothquant_scales(torch.ones(4), torch.ones(2, 4), alpha=1.5)
    with pytest.raises(ValueError):
        smoothquant_scales(torch.ones(3), torch.ones(2, 4), alpha=0.5)


def test_smoothquant_conv_shapes(gen: torch.Generator) -> None:
    conv = torch.nn.Conv2d(6, 4, 3, padding=1)
    x = torch.randn(2, 6, 8, 8, generator=gen)
    s = smoothquant_scales(x.abs().amax(dim=(0, 2, 3)), conv.weight, 0.5)
    y = torch.nn.functional.conv2d(
        divide_input_channels(x, s, ch_axis=1),
        scale_weight_in_channels(conv.weight, s),
        conv.bias,
        padding=1,
    )
    torch.testing.assert_close(y, conv(x), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    ("text", "bits"), [("int4", 4), ("8", 8), ("fp16", 16), ("bf16", 16), ("fp32", 32), ("w6", 6)]
)
def test_parse_bits(text: str, bits: int) -> None:
    assert parse_bits(text) == bits


def test_parse_bits_rejects() -> None:
    with pytest.raises(ValueError):
        parse_bits("int12")
