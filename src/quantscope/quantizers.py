"""Fake-quantization primitives, calibration observers and SmoothQuant simulation.

Everything here is pure PyTorch, vectorized over channels, and differentiable-free
(quantscope is a post-training tool). The central objects are:

* :class:`QuantSpec` - *how* to quantize (bits, granularity, symmetry, observer).
* :class:`QParams` - *the result of calibration* (scale / zero-point, or a float cast).
* :func:`calibrate` + :meth:`QParams.apply` - observe a tensor, then fake-quantize.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch

Granularity = Literal["per_tensor", "per_channel"]
ObserverName = Literal["minmax", "percentile", "mse"]
FloatFormat = Literal["fp16", "bf16"]

INTEGER_BITS = (2, 3, 4, 5, 6, 7, 8)
FLOAT_BITS = (16, 32)
SUPPORTED_BITS = INTEGER_BITS + FLOAT_BITS

_EPS = 1e-12
_MAX_QUANTILE_ELEMENTS = 1 << 22


@dataclass(frozen=True)
class QuantSpec:
    """Describes how a tensor is quantized.

    Attributes:
        bits: 2-8 for integer fake-quantization, 16 for an FP16/BF16 round-trip,
            32 for the identity (FP32 passthrough).
        granularity: ``"per_tensor"`` or ``"per_channel"`` (along ``ch_axis``).
        symmetric: symmetric (zero-point 0, restricted range) or asymmetric (affine).
        observer: range estimator: ``"minmax"``, ``"percentile"`` or ``"mse"``.
        percentile: percentile used by the percentile observer (e.g. 99.9).
        float_format: format used when ``bits == 16``.
    """

    bits: int = 8
    granularity: Granularity = "per_tensor"
    symmetric: bool = True
    observer: ObserverName = "minmax"
    percentile: float = 99.9
    float_format: FloatFormat = "fp16"

    def __post_init__(self) -> None:
        if self.bits not in SUPPORTED_BITS:
            raise ValueError(f"bits must be one of {SUPPORTED_BITS}, got {self.bits}")
        if self.granularity not in ("per_tensor", "per_channel"):
            raise ValueError(f"unknown granularity {self.granularity!r}")
        if self.observer not in ("minmax", "percentile", "mse"):
            raise ValueError(f"unknown observer {self.observer!r}")
        if not 50.0 < self.percentile <= 100.0:
            raise ValueError("percentile must be in (50, 100]")
        if self.float_format not in ("fp16", "bf16"):
            raise ValueError(f"unknown float format {self.float_format!r}")

    @property
    def is_float(self) -> bool:
        return self.bits in FLOAT_BITS

    @property
    def qmin(self) -> int:
        return qrange(self.bits, self.symmetric)[0]

    @property
    def qmax(self) -> int:
        return qrange(self.bits, self.symmetric)[1]

    @property
    def label(self) -> str:
        if self.bits == 32:
            return "FP32"
        if self.bits == 16:
            return self.float_format.upper()
        gran = "pc" if self.granularity == "per_channel" else "pt"
        sym = "sym" if self.symmetric else "asym"
        return f"INT{self.bits}-{gran}-{sym}-{self.observer}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QuantSpec:
        return cls(**data)


def qrange(bits: int, symmetric: bool) -> tuple[int, int]:
    """Integer range for a bitwidth. Symmetric uses the restricted range."""
    if bits not in INTEGER_BITS:
        raise ValueError(f"integer range undefined for bits={bits}")
    if symmetric:
        top = 2 ** (bits - 1) - 1
        return -top, top
    return 0, 2**bits - 1


def _channels_first(x: torch.Tensor, ch_axis: int) -> torch.Tensor:
    """Reshape ``x`` to ``[C, N]`` with channels along ``ch_axis``."""
    return x.movedim(ch_axis, 0).reshape(x.shape[ch_axis], -1)


def _broadcast(v: torch.Tensor, x: torch.Tensor, ch_axis: int | None) -> torch.Tensor:
    if ch_axis is None or v.numel() == 1:
        return v.reshape(())
    shape = [1] * x.dim()
    shape[ch_axis] = -1
    return v.reshape(shape)


def _quantile_rows(rows: torch.Tensor, q: float) -> torch.Tensor:
    """Row-wise quantile that stays within torch.quantile's input-size limit."""
    n = rows.shape[1]
    if rows.numel() > _MAX_QUANTILE_ELEMENTS:
        keep = max(1, _MAX_QUANTILE_ELEMENTS // rows.shape[0])
        step = max(1, n // keep)
        rows = rows[:, ::step]
    return torch.quantile(rows, q, dim=1)


def observe_range(
    x: torch.Tensor, spec: QuantSpec, ch_axis: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimate a clipping range ``(lo, hi)`` for ``x``.

    Returns 1-D tensors of length C for per-channel specs, or 0-d tensors otherwise.
    """
    x = x.detach().float()
    per_channel = spec.granularity == "per_channel" and ch_axis is not None
    rows = _channels_first(x, ch_axis) if per_channel and ch_axis is not None else x.reshape(1, -1)
    if rows.shape[1] == 0:
        raise ValueError("cannot observe an empty tensor")

    if spec.observer == "minmax":
        lo, hi = rows.amin(dim=1), rows.amax(dim=1)
    elif spec.observer == "percentile":
        p = spec.percentile / 100.0
        if spec.symmetric:
            hi = _quantile_rows(rows.abs(), p)
            lo = -hi
        else:
            lo = _quantile_rows(rows, 1.0 - p)
            hi = _quantile_rows(rows, p)
    else:
        lo, hi = _mse_range(rows, spec)

    if not per_channel:
        return lo.reshape(()), hi.reshape(())
    return lo, hi


def _mse_range(
    rows: torch.Tensor, spec: QuantSpec, n_grid: int = 64, min_ratio: float = 0.2
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row grid search over clip ratios minimizing the fake-quantization MSE."""
    lo0, hi0 = rows.amin(dim=1), rows.amax(dim=1)
    best_err = torch.full_like(lo0, float("inf"))
    best_lo, best_hi = lo0.clone(), hi0.clone()
    for ratio in torch.linspace(min_ratio, 1.0, n_grid).tolist():
        lo, hi = lo0 * ratio, hi0 * ratio
        scale, zp = compute_qparams(lo, hi, spec)
        xq = fake_quantize(rows, scale.unsqueeze(1), zp.unsqueeze(1), spec.qmin, spec.qmax)
        err = (rows - xq).pow(2).mean(dim=1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_lo = torch.where(better, lo, best_lo)
        best_hi = torch.where(better, hi, best_hi)
    return best_lo, best_hi


def compute_qparams(
    lo: torch.Tensor, hi: torch.Tensor, spec: QuantSpec
) -> tuple[torch.Tensor, torch.Tensor]:
    """Turn a clipping range into ``(scale, zero_point)`` for an integer spec."""
    if spec.is_float:
        raise ValueError("float specs have no integer qparams")
    qmin, qmax = spec.qmin, spec.qmax
    if spec.symmetric:
        amax = torch.maximum(lo.abs(), hi.abs())
        scale = (amax / qmax).clamp(min=_EPS)
        zero_point = torch.zeros_like(scale)
    else:
        lo = torch.minimum(lo, torch.zeros_like(lo))
        hi = torch.maximum(hi, torch.zeros_like(hi))
        scale = ((hi - lo) / float(qmax - qmin)).clamp(min=_EPS)
        zero_point = (qmin - torch.round(lo / scale)).clamp(qmin, qmax)
    return scale, zero_point


def fake_quantize(
    x: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor,
    qmin: int,
    qmax: int,
) -> torch.Tensor:
    """Quantize-dequantize ``x`` (scale / zero-point must already broadcast)."""
    q = torch.clamp(torch.round(x / scale) + zero_point, qmin, qmax)
    return (q - zero_point) * scale


@dataclass
class QParams:
    """Calibrated quantization parameters for one tensor."""

    spec: QuantSpec
    scale: torch.Tensor | None = None
    zero_point: torch.Tensor | None = None
    ch_axis: int | None = None

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        """Fake-quantize ``x`` with these parameters (dtype is preserved)."""
        if self.spec.bits == 32:
            return x
        if self.spec.bits == 16:
            dtype = torch.float16 if self.spec.float_format == "fp16" else torch.bfloat16
            return x.to(dtype).to(x.dtype)
        assert self.scale is not None and self.zero_point is not None
        axis = self.ch_axis if self.scale.numel() > 1 else None
        scale = _broadcast(self.scale.to(x.device), x, axis)
        zp = _broadcast(self.zero_point.to(x.device), x, axis)
        return fake_quantize(x.float(), scale, zp, self.spec.qmin, self.spec.qmax).to(x.dtype)


def calibrate(x: torch.Tensor, spec: QuantSpec, ch_axis: int | None = None) -> QParams:
    """Observe ``x`` and return the :class:`QParams` that quantize it under ``spec``."""
    if spec.is_float:
        return QParams(spec=spec)
    per_channel = spec.granularity == "per_channel" and ch_axis is not None
    lo, hi = observe_range(x, spec, ch_axis if per_channel else None)
    scale, zp = compute_qparams(lo, hi, spec)
    return QParams(spec=spec, scale=scale, zero_point=zp, ch_axis=ch_axis if per_channel else None)


def quantize_tensor(x: torch.Tensor, spec: QuantSpec, ch_axis: int | None = 0) -> torch.Tensor:
    """One-shot calibrate + fake-quantize (per-channel along ``ch_axis`` if requested)."""
    return calibrate(x, spec, ch_axis).apply(x)


def levels_used(x: torch.Tensor, qparams: QParams) -> float:
    """Fraction of the integer grid actually occupied by ``x`` (1.0 = every level used)."""
    spec = qparams.spec
    if spec.is_float or qparams.scale is None or qparams.zero_point is None:
        return 1.0
    axis = qparams.ch_axis if qparams.scale.numel() > 1 else None
    scale = _broadcast(qparams.scale, x, axis)
    zp = _broadcast(qparams.zero_point, x, axis)
    q = torch.clamp(torch.round(x.float() / scale) + zp, spec.qmin, spec.qmax)
    if axis is None:
        used = float(torch.unique(q).numel())
        return used / (spec.qmax - spec.qmin + 1)
    rows = _channels_first(q, axis)
    fractions = [torch.unique(r).numel() / (spec.qmax - spec.qmin + 1) for r in rows]
    return float(sum(fractions) / len(fractions))


# --------------------------------------------------------------------------- SmoothQuant


def weight_in_channel_absmax(weight: torch.Tensor) -> torch.Tensor:
    """Per-input-channel max |W| for Linear ``[out, in]`` or Conv ``[out, in, *k]``."""
    w = weight.detach().abs().float()
    if w.dim() < 2:
        raise ValueError("weight must have at least 2 dimensions")
    return w.transpose(0, 1).reshape(w.shape[1], -1).amax(dim=1)


def smoothquant_scales(
    act_absmax: torch.Tensor, weight: torch.Tensor, alpha: float, eps: float = 1e-5
) -> torch.Tensor:
    """SmoothQuant migration factors ``s_j = max|X_j|^α / max|W_j|^(1-α)``.

    Dividing input channel ``j`` by ``s_j`` and multiplying the matching weight column by
    ``s_j`` leaves the floating-point layer output unchanged.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    w_absmax = weight_in_channel_absmax(weight)
    if act_absmax.shape != w_absmax.shape:
        raise ValueError(
            f"activation channels {tuple(act_absmax.shape)} do not match "
            f"weight input channels {tuple(w_absmax.shape)}"
        )
    a = act_absmax.detach().float().clamp(min=eps)
    w = w_absmax.clamp(min=eps)
    return (a.pow(alpha) / w.pow(1.0 - alpha)).clamp(min=eps)


def scale_weight_in_channels(weight: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Return ``W · diag(s)`` along the input-channel axis (axis 1)."""
    shape = [1] * weight.dim()
    shape[1] = -1
    return weight * s.to(weight.dtype).reshape(shape)


def divide_input_channels(x: torch.Tensor, s: torch.Tensor, ch_axis: int) -> torch.Tensor:
    """Return ``X · diag(s)^-1`` along ``ch_axis``."""
    shape = [1] * x.dim()
    shape[ch_axis] = -1
    return x / s.to(x.dtype).reshape(shape)


def parse_bits(text: str) -> int:
    """Parse ``"int4"``, ``"4"``, ``"fp16"``, ``"bf16"`` or ``"fp32"`` into a bitwidth."""
    t = text.strip().lower()
    for prefix in ("int", "fp", "bf", "w", "a"):
        if t.startswith(prefix):
            t = t[len(prefix) :]
            break
    bits = int(t)
    if bits not in SUPPORTED_BITS:
        raise ValueError(f"unsupported bitwidth {text!r}")
    return bits


def spec_with(spec: QuantSpec, **changes: Any) -> QuantSpec:
    """``dataclasses.replace`` with validation, typed for mypy."""
    data = spec.to_dict()
    data.update(changes)
    return QuantSpec.from_dict(data)
