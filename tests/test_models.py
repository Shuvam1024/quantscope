import pytest
import torch

from quantscope import metrics as M
from quantscope.models import (
    BENCHMARKS,
    MiniResNet,
    OutlierTransformer,
    build_benchmark,
    sensor_features,
    smooth_images,
    warm_batchnorm,
)


@pytest.mark.parametrize("name", sorted(BENCHMARKS))
def test_benchmarks_build_and_run(name: str) -> None:
    setup = build_benchmark(name, seed=0, small=True)
    with torch.no_grad():
        out = setup.model(setup.eval)
    assert out.shape[0] == setup.eval.shape[0]
    assert torch.isfinite(out).all()
    assert not setup.model.training


@pytest.mark.parametrize("name", sorted(BENCHMARKS))
def test_benchmarks_are_deterministic(name: str) -> None:
    a = build_benchmark(name, seed=3, small=True)
    b = build_benchmark(name, seed=3, small=True)
    assert torch.equal(a.calib, b.calib)
    with torch.no_grad():
        torch.testing.assert_close(a.model(a.eval), b.model(b.eval))


def test_unknown_benchmark() -> None:
    with pytest.raises(ValueError, match="unknown benchmark"):
        build_benchmark("vit")


def test_outlier_injection_preserves_fp32_function() -> None:
    gen = torch.Generator().manual_seed(0)
    model = OutlierTransformer(dim=32, depth=2, ff_dim=64, seq_len=8).eval()
    model.init_weights(gen)
    tokens = torch.randint(0, 512, (4, 8), generator=gen)
    with torch.no_grad():
        before = model(tokens)
        model.inject_outliers([1, 5], [50.0, 20.0])
        after = model(tokens)
    torch.testing.assert_close(before, after, rtol=1e-3, atol=1e-4)
    assert model.outlier_channels == [1, 5]
    with pytest.raises(ValueError):
        model.inject_outliers([1], [2.0])


def test_outlier_injection_creates_channel_outliers() -> None:
    setup = build_benchmark("transformer", small=True)
    model = setup.model
    assert isinstance(model, OutlierTransformer)
    captured: list[torch.Tensor] = []
    handle = model.blocks[0].qkv.register_forward_pre_hook(
        lambda _m, args: captured.append(args[0].detach())
    )
    with torch.no_grad():
        model(setup.calib)
    handle.remove()
    assert M.channel_outlier_ratio(captured[0], ch_axis=-1) > 10


def test_warm_batchnorm_sets_statistics() -> None:
    gen = torch.Generator().manual_seed(0)
    model = MiniResNet(widths=(8,))
    data = smooth_images(8, gen, 16) * 3 + 1
    warm_batchnorm(model, data, steps=1)
    assert not model.training
    assert float(model.stem_bn.num_batches_tracked) == 1
    assert float(model.stem_bn.running_var.mean()) != pytest.approx(1.0)


def test_synthetic_data_properties() -> None:
    gen = torch.Generator().manual_seed(0)
    imgs = smooth_images(16, gen)
    assert imgs.shape == (16, 3, 32, 32)
    assert float(imgs.std()) == pytest.approx(1.0, rel=0.05)
    feats = sensor_features(512, gen)
    stds = feats.std(dim=0)
    assert float(stds.max() / stds.median()) > 10
