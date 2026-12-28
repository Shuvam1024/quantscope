"""Layer discovery, calibration hooks, quantization simulation and sensitivity profiling.

Typical use::

    profiler = Profiler(model, calib_inputs, eval_inputs)
    result = profiler.profile([make_config(8), make_config(4)])
    print(result.most_sensitive("W4A8", k=5))

The model is never permanently modified: :meth:`Profiler.quantized` swaps fake-quantized
weights in and installs activation hooks only for the duration of a ``with`` block.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from . import metrics as M
from .quantizers import (
    QParams,
    QuantSpec,
    calibrate,
    divide_input_channels,
    levels_used,
    scale_weight_in_channels,
    smoothquant_scales,
)

QUANTIZABLE_TYPES: tuple[type[nn.Module], ...] = (nn.Linear, nn.Conv1d, nn.Conv2d)
NORM_TYPES: tuple[type[nn.Module], ...] = (
    nn.LayerNorm,
    nn.GroupNorm,
    nn.modules.batchnorm._BatchNorm,
    *((nn.RMSNorm,) if hasattr(nn, "RMSNorm") else ()),
)

Inputs = torch.Tensor | tuple[torch.Tensor, ...]


# --------------------------------------------------------------------------- configs


@dataclass(frozen=True)
class QuantConfig:
    """Weight + activation quantization recipe for one layer."""

    weight: QuantSpec = field(default_factory=lambda: QuantSpec(8, "per_channel"))
    act: QuantSpec = field(default_factory=lambda: QuantSpec(8, "per_tensor"))
    smooth_alpha: float | None = None
    name: str = ""

    def __post_init__(self) -> None:
        if self.smooth_alpha is not None and not 0.0 <= self.smooth_alpha <= 1.0:
            raise ValueError("smooth_alpha must be in [0, 1]")

    @property
    def label(self) -> str:
        if self.name:
            return self.name
        wb, ab = self.weight.bits, self.act.bits
        if wb >= 16 and ab >= 16:
            text = "FP32" if wb == 32 and ab == 32 else self.weight.float_format.upper()
        else:
            text = f"W{wb}A{ab}"
            if not self.weight.is_float and self.weight.granularity == "per_tensor":
                text += "-pt"
        if self.smooth_alpha is not None:
            text += f"+SQ{self.smooth_alpha:g}"
        return text

    def to_dict(self) -> dict[str, Any]:
        return {
            "weight": self.weight.to_dict(),
            "act": self.act.to_dict(),
            "smooth_alpha": self.smooth_alpha,
            "name": self.name,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> QuantConfig:
        return cls(
            weight=QuantSpec.from_dict(dict(data["weight"])),
            act=QuantSpec.from_dict(dict(data["act"])),
            smooth_alpha=data.get("smooth_alpha"),
            name=data.get("name", ""),
        )


def make_config(
    weight_bits: int,
    act_bits: int | None = None,
    granularity: str = "per_channel",
    weight_observer: str = "minmax",
    act_observer: str = "minmax",
    symmetric_act: bool = True,
    smooth_alpha: float | None = None,
    name: str = "",
) -> QuantConfig:
    """Convenience constructor. ``act_bits`` defaults to 8 (or 16 for FP16 weights)."""
    if act_bits is None:
        act_bits = weight_bits if weight_bits >= 16 else 8
    weight = QuantSpec.from_dict(
        {"bits": weight_bits, "granularity": granularity, "observer": weight_observer}
    )
    act = QuantSpec.from_dict(
        {
            "bits": act_bits,
            "granularity": "per_tensor",
            "observer": act_observer,
            "symmetric": symmetric_act,
        }
    )
    return QuantConfig(weight=weight, act=act, smooth_alpha=smooth_alpha, name=name)


def parse_config(text: str) -> QuantConfig:
    """Parse labels like ``W4A8``, ``W8A8-pt``, ``W8A8+SQ0.5``, ``FP16``, ``BF16``, ``FP32``."""
    t = text.strip().upper()
    alpha: float | None = None
    if "+SQ" in t:
        t, a = t.split("+SQ", 1)
        alpha = float(a)
    if t in ("FP16", "BF16", "FP32"):
        bits = 32 if t == "FP32" else 16
        fmt = "bf16" if t == "BF16" else "fp16"
        spec = QuantSpec(bits=bits, float_format=fmt)  # type: ignore[arg-type]
        return QuantConfig(weight=spec, act=spec, smooth_alpha=alpha)
    gran = "per_channel"
    if t.endswith("-PT"):
        gran, t = "per_tensor", t[:-3]
    elif t.endswith("-PC"):
        t = t[:-3]
    if not t.startswith("W") or "A" not in t:
        raise ValueError(f"cannot parse quantization config {text!r}")
    w, a_bits = t[1:].split("A", 1)
    return make_config(int(w), int(a_bits), granularity=gran, smooth_alpha=alpha)


# --------------------------------------------------------------------------- layers


@dataclass
class LayerInfo:
    """A quantizable layer discovered in a model."""

    name: str
    kind: str
    n_params: int
    weight_shape: tuple[int, ...]
    act_axis: int
    groups: int = 1
    exec_index: int = -1
    norm_fed: bool = False


def discover_layers(
    model: nn.Module,
    types: tuple[type[nn.Module], ...] = QUANTIZABLE_TYPES,
    skip: Iterable[str] = (),
) -> list[LayerInfo]:
    """Find quantizable layers (Linear / Conv1d / Conv2d by default) in definition order."""
    skipped = set(skip)
    found: list[LayerInfo] = []
    for name, module in model.named_modules():
        if not isinstance(module, types) or name in skipped:
            continue
        weight = getattr(module, "weight", None)
        if not isinstance(weight, torch.Tensor):
            continue
        groups = int(getattr(module, "groups", 1))
        act_axis = -1 if isinstance(module, nn.Linear) else 1
        found.append(
            LayerInfo(
                name=name,
                kind=type(module).__name__,
                n_params=weight.numel(),
                weight_shape=tuple(weight.shape),
                act_axis=act_axis,
                groups=groups,
            )
        )
    return found


@dataclass
class LayerStats:
    """Quantization-independent diagnostics for one layer."""

    name: str
    kind: str
    n_params: int
    exec_index: int
    norm_fed: bool
    act_kurtosis: float
    act_outlier_ratio: float
    act_channel_ratio: float
    act_absmax: float
    weight_kurtosis: float
    weight_range_util: float
    weight_levels_int8: float


@dataclass
class LocalMetrics:
    """Layer-local error: one layer quantized, evaluated on its recorded FP32 input."""

    sqnr: float
    cosine: float
    nmse: float
    kl: float
    weight_sqnr: float
    act_sqnr: float


@dataclass
class OutputMetrics:
    """End-to-end error of the model output against the FP32 reference."""

    sqnr: float
    cosine: float
    nmse: float
    kl: float
    top1: float | None


@dataclass
class _Record:
    sample: torch.Tensor
    channel_absmax: torch.Tensor


def _call(model: nn.Module, data: Inputs) -> torch.Tensor:
    out = model(*data) if isinstance(data, tuple) else model(data)
    return _as_tensor(out)


def _as_tensor(out: Any) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    if isinstance(out, Mapping):
        out = list(out.values())
    if isinstance(out, list | tuple):
        for item in out:
            if isinstance(item, torch.Tensor):
                return item
    raise TypeError(f"model output of type {type(out).__name__} has no tensor")


def _to(data: Inputs, device: torch.device) -> Inputs:
    if isinstance(data, tuple):
        return tuple(d.to(device) for d in data)
    return data.to(device)


def output_metrics(ref: torch.Tensor, test: torch.Tensor) -> OutputMetrics:
    """Compare a quantized model output to the FP32 reference."""
    is_logits = ref.dim() >= 2 and ref.shape[-1] > 1
    return OutputMetrics(
        sqnr=M.sqnr_db(ref, test),
        cosine=M.cosine_similarity(ref, test),
        nmse=M.nmse(ref, test),
        kl=M.softmax_kl(ref, test) if is_logits else M.histogram_kl(ref, test),
        top1=M.top1_agreement(ref, test) if is_logits else None,
    )


# --------------------------------------------------------------------------- profiler


class Profiler:
    """Calibrates a model once, then simulates any per-layer quantization assignment."""

    def __init__(
        self,
        model: nn.Module,
        calib: Inputs,
        eval_data: Inputs | None = None,
        layers: Sequence[LayerInfo] | None = None,
        max_samples: int = 64,
        device: str | torch.device = "cpu",
        model_name: str = "model",
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.calib = _to(calib, self.device)
        self.eval_data = _to(eval_data, self.device) if eval_data is not None else self.calib
        self.max_samples = max_samples
        self.model_name = model_name
        found = list(layers) if layers is not None else discover_layers(model)
        if not found:
            raise ValueError("no quantizable layers found")
        self._modules = dict(model.named_modules())
        self._info = {info.name: info for info in found}
        self._records: dict[str, _Record] = {}
        self._reference: torch.Tensor | None = None

    # ---------------------------------------------------------------- calibration

    @torch.no_grad()
    def calibrate(self) -> None:
        """Run the calibration data once, recording each layer's input sample."""
        norm_outputs: list[torch.Tensor] = []
        norm_ptrs: set[int] = set()
        order: list[str] = []
        handles = []

        def norm_hook(_m: nn.Module, _args: Any, out: Any) -> None:
            if isinstance(out, torch.Tensor):
                norm_outputs.append(out)
                norm_ptrs.add(out.data_ptr())

        def make_hook(name: str) -> Any:
            info = self._info[name]

            def hook(_m: nn.Module, args: tuple[Any, ...]) -> None:
                if name in self._records or not args or not isinstance(args[0], torch.Tensor):
                    return
                x = args[0]
                info.norm_fed = x.data_ptr() in norm_ptrs
                info.exec_index = len(order)
                order.append(name)
                sample = x[: self.max_samples].detach().clone()
                self._records[name] = _Record(sample, M.channel_absmax(x, info.act_axis))

            return hook

        for module in self.model.modules():
            if isinstance(module, NORM_TYPES):
                handles.append(module.register_forward_hook(norm_hook))
        for name in self._info:
            handles.append(self._modules[name].register_forward_pre_hook(make_hook(name)))
        self._records.clear()
        try:
            _call(self.model, self.calib)
        finally:
            for h in handles:
                h.remove()
        unused = [n for n in self._info if n not in self._records]
        for name in unused:  # defined but never called: drop from the analysis
            del self._info[name]
        self._reference = _call(self.model, self.eval_data).detach()

    def _ensure_calibrated(self) -> None:
        if self._reference is None:
            self.calibrate()

    @property
    def layers(self) -> list[LayerInfo]:
        """Calibrated layers in execution order."""
        self._ensure_calibrated()
        return sorted(self._info.values(), key=lambda i: i.exec_index)

    @property
    def layer_names(self) -> list[str]:
        return [info.name for info in self.layers]

    @property
    def reference(self) -> torch.Tensor:
        self._ensure_calibrated()
        assert self._reference is not None
        return self._reference

    def record(self, name: str) -> torch.Tensor:
        """Recorded FP32 input sample of a layer."""
        self._ensure_calibrated()
        return self._records[name].sample

    # ---------------------------------------------------------------- simulation

    def _smoothing(self, name: str, config: QuantConfig) -> torch.Tensor | None:
        info = self._info[name]
        if config.smooth_alpha is None or info.groups != 1:
            return None
        weight = self._modules[name].weight
        assert isinstance(weight, torch.Tensor)
        return smoothquant_scales(self._records[name].channel_absmax, weight, config.smooth_alpha)

    def _act_qparams(self, name: str, config: QuantConfig, s: torch.Tensor | None) -> QParams:
        info = self._info[name]
        x = self._records[name].sample
        if s is not None:
            x = divide_input_channels(x, s, info.act_axis)
        axis = info.act_axis % x.dim()
        return calibrate(x, config.act, ch_axis=axis)

    @contextmanager
    def quantized(self, assignment: Mapping[str, QuantConfig]) -> Iterator[None]:
        """Temporarily fake-quantize the layers in ``assignment`` (others stay FP32)."""
        self._ensure_calibrated()
        unknown = set(assignment) - set(self._info)
        if unknown:
            raise KeyError(f"unknown layers: {sorted(unknown)}")
        saved: list[tuple[torch.Tensor, torch.Tensor]] = []
        handles = []
        try:
            with torch.no_grad():
                for name, config in assignment.items():
                    module = self._modules[name]
                    weight = module.weight
                    assert isinstance(weight, torch.Tensor)
                    s = self._smoothing(name, config)
                    w = scale_weight_in_channels(weight, s) if s is not None else weight
                    wq = calibrate(w, config.weight, ch_axis=0).apply(w)
                    saved.append((weight, weight.detach().clone()))
                    weight.copy_(wq)
                    act_qp = self._act_qparams(name, config, s)
                    handles.append(
                        module.register_forward_pre_hook(
                            _act_hook(act_qp, s, self._info[name].act_axis)
                        )
                    )
            yield
        finally:
            for h in handles:
                h.remove()
            with torch.no_grad():
                for weight, original in saved:
                    weight.copy_(original)

    @torch.no_grad()
    def run(self, assignment: Mapping[str, QuantConfig] | None = None) -> torch.Tensor:
        """Model output on the evaluation data under an assignment."""
        self._ensure_calibrated()
        with self.quantized(assignment or {}):
            return _call(self.model, self.eval_data).detach()

    def evaluate(self, assignment: Mapping[str, QuantConfig]) -> OutputMetrics:
        """End-to-end metrics of an assignment against the FP32 reference."""
        return output_metrics(self.reference, self.run(assignment))

    def uniform(self, config: QuantConfig) -> dict[str, QuantConfig]:
        """Assignment that applies ``config`` to every layer."""
        return dict.fromkeys(self.layer_names, config)

    # ---------------------------------------------------------------- diagnostics

    @torch.no_grad()
    def layer_stats(self) -> list[LayerStats]:
        stats = []
        for info in self.layers:
            x = self._records[info.name].sample
            weight = self._modules[info.name].weight
            assert isinstance(weight, torch.Tensor)
            w = weight.detach()
            wq8 = calibrate(w, QuantSpec(8, "per_tensor"))
            stats.append(
                LayerStats(
                    name=info.name,
                    kind=info.kind,
                    n_params=info.n_params,
                    exec_index=info.exec_index,
                    norm_fed=info.norm_fed,
                    act_kurtosis=M.kurtosis(x),
                    act_outlier_ratio=M.outlier_ratio(x),
                    act_channel_ratio=M.channel_outlier_ratio(x, info.act_axis),
                    act_absmax=float(x.abs().max()),
                    weight_kurtosis=M.kurtosis(w),
                    weight_range_util=M.weight_range_utilization(w),
                    weight_levels_int8=levels_used(w, wq8),
                )
            )
        return stats

    @torch.no_grad()
    def local_metrics(self, name: str, config: QuantConfig) -> LocalMetrics:
        """Quantize one layer and compare its output on the recorded FP32 input."""
        self._ensure_calibrated()
        module = self._modules[name]
        info = self._info[name]
        x = self._records[name].sample
        ref = _as_tensor(module(x))
        weight = module.weight
        assert isinstance(weight, torch.Tensor)
        s = self._smoothing(name, config)
        w = scale_weight_in_channels(weight, s) if s is not None else weight
        xs = divide_input_channels(x, s, info.act_axis) if s is not None else x
        act_qp = self._act_qparams(name, config, s)
        with self.quantized({name: config}):
            out = _as_tensor(module(x))
        return LocalMetrics(
            sqnr=M.sqnr_db(ref, out),
            cosine=M.cosine_similarity(ref, out),
            nmse=M.nmse(ref, out),
            kl=M.histogram_kl(ref, out),
            weight_sqnr=M.sqnr_db(w, calibrate(w, config.weight, ch_axis=0).apply(w)),
            act_sqnr=M.sqnr_db(xs, act_qp.apply(xs)),
        )

    def isolation(self, config: QuantConfig) -> dict[str, OutputMetrics]:
        """Quantize each layer alone and measure the end-to-end output error."""
        return {name: self.evaluate({name: config}) for name in self.layer_names}

    def cumulative(self, config: QuantConfig) -> list[OutputMetrics]:
        """Quantize layers ``1..i`` in execution order; one entry per prefix length."""
        names = self.layer_names
        return [self.evaluate(dict.fromkeys(names[: i + 1], config)) for i in range(len(names))]

    def smoothquant_sweep(
        self, base: QuantConfig, alphas: Sequence[float] = (0.0, 0.25, 0.5, 0.75)
    ) -> dict[str, dict[str, float]]:
        """Local SQNR per layer and end-to-end SQNR for each SmoothQuant ``alpha``.

        Returns ``{f"{alpha:g}": {layer: local_sqnr, ..., "__model__": e2e_sqnr}}``, with
        key ``"none"`` for the un-smoothed baseline.
        """
        out: dict[str, dict[str, float]] = {}
        variants: list[tuple[str, QuantConfig]] = [("none", _with_alpha(base, None))]
        variants += [(f"{a:g}", _with_alpha(base, a)) for a in alphas]
        for key, cfg in variants:
            row = {n: self.local_metrics(n, cfg).sqnr for n in self.layer_names}
            row["__model__"] = self.evaluate(self.uniform(cfg)).sqnr
            out[key] = row
        return out

    def profile(
        self,
        configs: Sequence[QuantConfig],
        isolation: bool = True,
        cumulative: Sequence[str] | bool = True,
    ) -> ProfileResult:
        """Run every diagnostic for every config and return a serializable result.

        Args:
            configs: quantization recipes to evaluate per layer.
            isolation: compute single-layer end-to-end sensitivity (needed by the solver).
            cumulative: ``True`` for the first config only, a list of labels, or ``False``.
        """
        if not configs:
            raise ValueError("need at least one config")
        labels = [c.label for c in configs]
        if len(set(labels)) != len(labels):
            raise ValueError(f"duplicate config labels: {labels}")
        if cumulative is True:
            cum_labels = [labels[0]]
        elif cumulative is False:
            cum_labels = []
        else:
            cum_labels = list(cumulative)
        result = ProfileResult(
            model_name=self.model_name,
            layers=self.layer_stats(),
            configs=list(configs),
        )
        for cfg in configs:
            result.local[cfg.label] = {n: self.local_metrics(n, cfg) for n in self.layer_names}
            if isolation:
                result.isolation[cfg.label] = self.isolation(cfg)
            if cfg.label in cum_labels:
                result.cumulative[cfg.label] = self.cumulative(cfg)
            result.uniform[cfg.label] = self.evaluate(self.uniform(cfg))
        return result


def _with_alpha(cfg: QuantConfig, alpha: float | None) -> QuantConfig:
    return QuantConfig(weight=cfg.weight, act=cfg.act, smooth_alpha=alpha)


def _act_hook(act_qp: QParams, s: torch.Tensor | None, axis: int) -> Any:
    def hook(_m: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
        x = args[0]
        if s is not None:
            x = divide_input_channels(x, s, axis)
        return (act_qp.apply(x), *args[1:])

    return hook


# --------------------------------------------------------------------------- results


def _clean(value: Any) -> Any:
    """Make floats JSON-safe (inf/nan -> None)."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    return value


def _num(value: Any) -> float:
    return float("nan") if value is None else float(value)


@dataclass
class ProfileResult:
    """Everything the solver, plots and report need; contains no tensors."""

    model_name: str
    layers: list[LayerStats]
    configs: list[QuantConfig]
    local: dict[str, dict[str, LocalMetrics]] = field(default_factory=dict)
    isolation: dict[str, dict[str, OutputMetrics]] = field(default_factory=dict)
    cumulative: dict[str, list[OutputMetrics]] = field(default_factory=dict)
    uniform: dict[str, OutputMetrics] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def layer_names(self) -> list[str]:
        return [layer.name for layer in self.layers]

    @property
    def labels(self) -> list[str]:
        return [c.label for c in self.configs]

    @property
    def total_params(self) -> int:
        return sum(layer.n_params for layer in self.layers)

    def config(self, label: str) -> QuantConfig:
        for cfg in self.configs:
            if cfg.label == label:
                return cfg
        raise KeyError(f"config {label!r} not profiled; have {self.labels}")

    def most_sensitive(self, label: str, k: int = 5) -> list[tuple[str, float]]:
        """The ``k`` layers with the lowest isolation SQNR under ``label``."""
        iso = self.isolation[label]
        ranked = sorted(iso.items(), key=lambda kv: kv[1].sqnr)
        return [(name, m.sqnr) for name, m in ranked[:k]]

    def to_dict(self) -> dict[str, Any]:
        return _clean(
            {
                "model_name": self.model_name,
                "layers": [asdict(layer) for layer in self.layers],
                "configs": [c.to_dict() for c in self.configs],
                "local": {k: {n: asdict(m) for n, m in v.items()} for k, v in self.local.items()},
                "isolation": {
                    k: {n: asdict(m) for n, m in v.items()} for k, v in self.isolation.items()
                },
                "cumulative": {k: [asdict(m) for m in v] for k, v in self.cumulative.items()},
                "uniform": {k: asdict(m) for k, m in self.uniform.items()},
                "extra": self.extra,
            }
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProfileResult:
        def out(d: Mapping[str, Any]) -> OutputMetrics:
            return OutputMetrics(
                sqnr=_num(d["sqnr"]),
                cosine=_num(d["cosine"]),
                nmse=_num(d["nmse"]),
                kl=_num(d["kl"]),
                top1=None if d.get("top1") is None else float(d["top1"]),
            )

        def loc(d: Mapping[str, Any]) -> LocalMetrics:
            return LocalMetrics(**{k: _num(v) for k, v in d.items()})

        def stats(d: Mapping[str, Any]) -> LayerStats:
            vals = dict(d)
            for key in (
                "act_kurtosis",
                "act_outlier_ratio",
                "act_channel_ratio",
                "act_absmax",
                "weight_kurtosis",
                "weight_range_util",
                "weight_levels_int8",
            ):
                vals[key] = _num(vals[key])
            return LayerStats(**vals)

        return cls(
            model_name=data["model_name"],
            layers=[stats(d) for d in data["layers"]],
            configs=[QuantConfig.from_dict(c) for c in data["configs"]],
            local={k: {n: loc(m) for n, m in v.items()} for k, v in data["local"].items()},
            isolation={k: {n: out(m) for n, m in v.items()} for k, v in data["isolation"].items()},
            cumulative={k: [out(m) for m in v] for k, v in data["cumulative"].items()},
            uniform={k: out(m) for k, m in data["uniform"].items()},
            extra=dict(data.get("extra", {})),
        )

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2))
        return p

    @classmethod
    def load(cls, path: str | Path) -> ProfileResult:
        return cls.from_dict(json.loads(Path(path).read_text()))
