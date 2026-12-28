import json
import math

import pytest
import torch
from torch import nn

from quantscope.models import BenchmarkSetup, build_benchmark
from quantscope.profiler import (
    OutputMetrics,
    Profiler,
    ProfileResult,
    QuantConfig,
    discover_layers,
    make_config,
    output_metrics,
    parse_config,
)
from quantscope.quantizers import QuantSpec


class TwoInput(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Linear(4, 3)
        self.b = nn.Linear(4, 3)
        self.unused = nn.Linear(2, 2)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"out": self.a(x) + self.b(y)}


# --------------------------------------------------------------------------- configs


@pytest.mark.parametrize(
    ("text", "wbits", "abits", "gran", "alpha"),
    [
        ("W4A8", 4, 8, "per_channel", None),
        ("w8a8-pt", 8, 8, "per_tensor", None),
        ("W8A8+SQ0.5", 8, 8, "per_channel", 0.5),
        ("W3A6-pc", 3, 6, "per_channel", None),
        ("FP16", 16, 16, "per_tensor", None),
    ],
)
def test_parse_config(text: str, wbits: int, abits: int, gran: str, alpha: float | None) -> None:
    cfg = parse_config(text)
    assert cfg.weight.bits == wbits and cfg.act.bits == abits
    assert cfg.smooth_alpha == alpha
    if wbits < 16:
        assert cfg.weight.granularity == gran
        assert parse_config(cfg.label) == cfg


def test_parse_config_rejects_garbage() -> None:
    with pytest.raises(ValueError):
        parse_config("int4")


def test_config_labels_and_roundtrip() -> None:
    assert make_config(4).label == "W4A8"
    assert make_config(16).label == "FP16"
    assert parse_config("BF16").label == "BF16"
    assert parse_config("FP32").label == "FP32"
    assert make_config(8, granularity="per_tensor", smooth_alpha=0.75).label == "W8A8-pt+SQ0.75"
    assert make_config(8, name="custom").label == "custom"
    cfg = make_config(4, 6, weight_observer="mse", smooth_alpha=0.5)
    assert QuantConfig.from_dict(json.loads(json.dumps(cfg.to_dict()))) == cfg
    with pytest.raises(ValueError):
        make_config(8, smooth_alpha=2.0)


# --------------------------------------------------------------------------- discovery


def test_discover_layers_finds_all_types() -> None:
    model = build_benchmark("resnet", small=True).model
    layers = discover_layers(model)
    kinds = {layer.kind for layer in layers}
    assert kinds == {"Conv2d", "Linear"}
    assert all(layer.n_params > 0 for layer in layers)
    assert discover_layers(model, skip=["fc"])[-1].name != "fc"
    conv = next(layer for layer in layers if layer.kind == "Conv2d")
    assert conv.act_axis == 1


def test_profiler_requires_layers() -> None:
    with pytest.raises(ValueError):
        Profiler(nn.Sequential(nn.ReLU()), torch.randn(2, 3))


# --------------------------------------------------------------------------- calibration


def test_calibration_order_and_norm_detection(transformer_profiler: Profiler) -> None:
    names = transformer_profiler.layer_names
    assert names[0] == "blocks.0.qkv"
    assert names[-1] == "head"
    assert [i.exec_index for i in transformer_profiler.layers] == list(range(len(names)))
    fed = {i.name for i in transformer_profiler.layers if i.norm_fed}
    assert {"blocks.0.qkv", "blocks.0.fc1", "blocks.1.qkv"} <= fed
    # head consumes mean(norm(x)), a new tensor, so it is not directly norm-fed
    assert fed.isdisjoint({"blocks.0.fc2", "blocks.0.proj", "head"})


def test_unused_layers_are_dropped_and_multi_input_works() -> None:
    torch.manual_seed(0)
    model = TwoInput()
    data = (torch.randn(8, 4), torch.randn(8, 4))
    profiler = Profiler(model, data)
    assert profiler.layer_names == ["a", "b"]
    assert profiler.reference.shape == (8, 3)
    assert profiler.evaluate(profiler.uniform(make_config(8))).sqnr > 30


def test_max_samples_caps_records(tiny_transformer: BenchmarkSetup) -> None:
    s = tiny_transformer
    profiler = Profiler(s.model, s.calib, max_samples=5)
    assert profiler.record("blocks.0.qkv").shape[0] == 5


# --------------------------------------------------------------------------- simulation


def test_quantized_context_restores_weights(transformer_profiler: Profiler) -> None:
    model = transformer_profiler.model
    before = {k: v.clone() for k, v in model.state_dict().items()}
    n_hooks = sum(len(m._forward_pre_hooks) for m in model.modules())
    with transformer_profiler.quantized(transformer_profiler.uniform(make_config(2))):
        changed = any(not torch.equal(before[k], v) for k, v in model.state_dict().items())
        assert changed
    for k, v in model.state_dict().items():
        assert torch.equal(before[k], v), k
    assert sum(len(m._forward_pre_hooks) for m in model.modules()) == n_hooks


def test_quantized_context_restores_on_error(transformer_profiler: Profiler) -> None:
    w = transformer_profiler.model.head.weight.detach().clone()
    with (
        pytest.raises(RuntimeError),
        transformer_profiler.quantized({"head": make_config(2)}),
    ):
        raise RuntimeError("boom")
    assert torch.equal(transformer_profiler.model.head.weight, w)


def test_unknown_layer_rejected(transformer_profiler: Profiler) -> None:
    with pytest.raises(KeyError):
        transformer_profiler.run({"nope": make_config(8)})


def test_empty_and_fp32_assignments_are_exact(transformer_profiler: Profiler) -> None:
    ref = transformer_profiler.reference
    assert torch.equal(transformer_profiler.run({}), ref)
    fp32 = transformer_profiler.uniform(parse_config("FP32"))
    assert torch.equal(transformer_profiler.run(fp32), ref)


def test_smoothquant_without_quantization_is_identity(transformer_profiler: Profiler) -> None:
    cfg = QuantConfig(weight=QuantSpec(32), act=QuantSpec(32), smooth_alpha=0.5)
    out = transformer_profiler.run(transformer_profiler.uniform(cfg))
    torch.testing.assert_close(out, transformer_profiler.reference, rtol=1e-3, atol=1e-4)


def test_more_bits_means_less_error(transformer_profiler: Profiler) -> None:
    sqnrs = [
        transformer_profiler.evaluate(transformer_profiler.uniform(make_config(b, 16))).sqnr
        for b in (3, 4, 6, 8)
    ]
    assert sqnrs == sorted(sqnrs)


def test_output_metrics_for_regression_outputs() -> None:
    ref = torch.randn(10)
    m = output_metrics(ref, ref + 0.01)
    assert m.top1 is None and m.sqnr > 30


# --------------------------------------------------------------------------- diagnostics


def test_layer_stats_flag_outlier_layers(transformer_profiler: Profiler) -> None:
    stats = {s.name: s for s in transformer_profiler.layer_stats()}
    assert stats["blocks.0.qkv"].act_channel_ratio > 10 * stats["blocks.0.proj"].act_channel_ratio
    assert stats["blocks.0.qkv"].act_kurtosis > 10
    for s in stats.values():
        assert 0 < s.weight_range_util <= 1
        assert 0 < s.weight_levels_int8 <= 1


def test_local_metrics_consistency(transformer_profiler: Profiler) -> None:
    loc8 = transformer_profiler.local_metrics("blocks.0.fc2", make_config(8))
    loc4 = transformer_profiler.local_metrics("blocks.0.fc2", make_config(4))
    assert loc8.sqnr > loc4.sqnr
    assert loc8.weight_sqnr > loc4.weight_sqnr + 15
    assert loc8.nmse == pytest.approx(10 ** (-loc8.sqnr / 10), rel=1e-6)
    assert -1 <= loc8.cosine <= 1


def test_smoothquant_rescues_outlier_layer(transformer_profiler: Profiler) -> None:
    plain = transformer_profiler.local_metrics("blocks.0.qkv", parse_config("W8A8"))
    smooth = transformer_profiler.local_metrics("blocks.0.qkv", parse_config("W8A8+SQ0.5"))
    assert smooth.act_sqnr > plain.act_sqnr + 10
    assert smooth.sqnr > plain.sqnr + 6


def test_smoothquant_sweep(transformer_profiler: Profiler) -> None:
    sweep = transformer_profiler.smoothquant_sweep(make_config(8), alphas=(0.5,))
    assert set(sweep) == {"none", "0.5"}
    assert sweep["0.5"]["__model__"] > sweep["none"]["__model__"]
    assert "blocks.0.qkv" in sweep["none"]


def test_cumulative_curve_ends_at_uniform(transformer_profiler: Profiler) -> None:
    cfg = make_config(4)
    curve = transformer_profiler.cumulative(cfg)
    assert len(curve) == len(transformer_profiler.layer_names)
    full = transformer_profiler.evaluate(transformer_profiler.uniform(cfg))
    assert curve[-1].sqnr == pytest.approx(full.sqnr)
    assert curve[0].sqnr > curve[-1].sqnr


# --------------------------------------------------------------------------- results


def test_profile_contents(transformer_profile: ProfileResult) -> None:
    res = transformer_profile
    assert res.labels == ["W4A8", "W8A8", "FP16", "W8A8+SQ0.5", "W4A8-pt"]
    assert set(res.isolation) == set(res.labels)
    assert list(res.cumulative) == ["W4A8"]
    assert res.uniform["FP16"].sqnr > res.uniform["W8A8"].sqnr > res.uniform["W4A8"].sqnr
    assert res.uniform["W8A8+SQ0.5"].sqnr > res.uniform["W8A8"].sqnr
    assert res.total_params == sum(layer.n_params for layer in res.layers)
    worst = res.most_sensitive("W4A8", k=3)
    assert len(worst) == 3 and worst[0][1] <= worst[1][1] <= worst[2][1]
    with pytest.raises(KeyError):
        res.config("W2A2")


def test_profile_json_roundtrip(transformer_profile: ProfileResult, tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = transformer_profile.save(tmp_path / "p" / "profile.json")
    loaded = ProfileResult.load(path)
    assert loaded.layer_names == transformer_profile.layer_names
    assert loaded.configs == transformer_profile.configs
    a = loaded.isolation["W4A8"]["head"]
    b = transformer_profile.isolation["W4A8"]["head"]
    assert a.sqnr == pytest.approx(b.sqnr)
    assert loaded.cumulative["W4A8"][3].cosine == pytest.approx(
        transformer_profile.cumulative["W4A8"][3].cosine
    )
    assert json.loads(path.read_text())["model_name"] == "transformer"


def test_profile_handles_non_finite_values(tmp_path) -> None:  # type: ignore[no-untyped-def]
    res = ProfileResult(model_name="m", layers=[], configs=[make_config(8)])
    res.uniform["W8A8"] = OutputMetrics(math.inf, 1.0, 0.0, 0.0, None)
    loaded = ProfileResult.load(res.save(tmp_path / "r.json"))
    assert math.isnan(loaded.uniform["W8A8"].sqnr)


def test_profile_validates_configs(transformer_profiler: Profiler) -> None:
    with pytest.raises(ValueError):
        transformer_profiler.profile([])
    with pytest.raises(ValueError):
        transformer_profiler.profile([make_config(8), make_config(8)])
    res = transformer_profiler.profile([make_config(8)], isolation=False, cumulative=False)
    assert res.isolation == {} and res.cumulative == {}
