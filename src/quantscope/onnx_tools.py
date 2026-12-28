"""Optional ONNX helpers: export a model and inspect the weights of any ONNX graph.

``inspect_onnx`` needs only the ``onnx`` package (``pip install quantscope[onnx]``) and works
on models exported from any framework: it reports, for every weight initializer, how
much signal survives weight quantization at each bitwidth, so you can spot fragile
layers before you ever run the model.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from . import metrics as M
from .quantizers import QuantSpec, quantize_tensor


def _require_onnx() -> Any:
    try:
        import onnx
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            "ONNX support needs the optional dependency: pip install 'quantscope[onnx]'"
        ) from exc
    return onnx


def export_onnx(
    model: nn.Module,
    example: torch.Tensor | tuple[torch.Tensor, ...],
    path: str | Path,
    opset: int = 17,
) -> Path:
    """Export ``model`` to ONNX (TorchScript exporter when available, else torch.export)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    args = example if isinstance(example, tuple) else (example,)
    model = model.eval()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            torch.onnx.export(model, args, str(p), opset_version=opset, dynamo=False)
        except (TypeError, RuntimeError):  # pragma: no cover - depends on the torch version
            torch.onnx.export(model, args, str(p), opset_version=opset)
    return p


@dataclass
class OnnxWeightReport:
    """Weight-only quantization diagnostics for one ONNX initializer."""

    name: str
    shape: tuple[int, ...]
    consumers: list[str]
    n_params: int
    kurtosis: float
    range_util: float
    sqnr: dict[str, float] = field(default_factory=dict)


def inspect_onnx(
    path: str | Path,
    bits: Sequence[int] = (8, 4),
    min_params: int = 64,
) -> list[OnnxWeightReport]:
    """Weight SQNR per initializer for per-tensor and per-channel (axis 0) quantization.

    Only initializers with at least 2 dimensions and ``min_params`` elements are
    considered (biases and norm gains are skipped). Results are sorted from the most to
    the least fragile at the lowest bitwidth with per-channel scales.
    """
    onnx = _require_onnx()
    from onnx import numpy_helper

    model = onnx.load(str(path))
    consumers: dict[str, list[str]] = {}
    for node in model.graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node.op_type)
    reports = []
    for init in model.graph.initializer:
        array = numpy_helper.to_array(init)
        if array.ndim < 2 or array.size < min_params or array.dtype.kind != "f":
            continue
        w = torch.from_numpy(array.astype("float32").copy())
        sqnr = {}
        for b in bits:
            for gran, tag in (("per_tensor", "pt"), ("per_channel", "pc")):
                spec = QuantSpec(bits=b, granularity=gran)  # type: ignore[arg-type]
                sqnr[f"int{b}-{tag}"] = M.sqnr_db(w, quantize_tensor(w, spec, ch_axis=0))
        reports.append(
            OnnxWeightReport(
                name=init.name,
                shape=tuple(int(d) for d in array.shape),
                consumers=sorted(set(consumers.get(init.name, []))),
                n_params=int(array.size),
                kurtosis=M.kurtosis(w),
                range_util=M.weight_range_utilization(w),
                sqnr=sqnr,
            )
        )
    key = f"int{min(bits)}-pc"
    reports.sort(key=lambda r: r.sqnr.get(key, 0.0))
    return reports
