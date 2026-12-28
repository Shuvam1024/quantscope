"""Numerical fidelity and distribution metrics used throughout quantscope.

All functions accept tensors of any shape (they are flattened) and return Python
floats, so results serialize to JSON without conversion.
"""

from __future__ import annotations

import math

import torch

_TINY = 1e-30


def _flat(x: torch.Tensor) -> torch.Tensor:
    return x.detach().reshape(-1).double()


def _check(ref: torch.Tensor, test: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if ref.shape != test.shape:
        raise ValueError(f"shape mismatch: {tuple(ref.shape)} vs {tuple(test.shape)}")
    return _flat(ref), _flat(test)


def nmse(ref: torch.Tensor, test: torch.Tensor) -> float:
    """Normalized MSE ``‖ref - test‖² / ‖ref‖²`` (0 = perfect)."""
    r, t = _check(ref, test)
    return float((r - t).pow(2).sum() / r.pow(2).sum().clamp(min=_TINY))


def sqnr_db(ref: torch.Tensor, test: torch.Tensor, cap: float = 200.0) -> float:
    """Signal-to-quantization-noise ratio in dB, capped at ``cap`` for exact matches."""
    e = nmse(ref, test)
    if e <= 0.0:
        return cap
    return min(cap, -10.0 * math.log10(e))


def nmse_to_sqnr(e: float, cap: float = 200.0) -> float:
    """Convert an NMSE value to SQNR in dB."""
    return cap if e <= 0.0 else min(cap, -10.0 * math.log10(e))


def sqnr_to_nmse(db: float) -> float:
    """Convert SQNR in dB to NMSE."""
    return 10.0 ** (-db / 10.0)


def cosine_similarity(ref: torch.Tensor, test: torch.Tensor) -> float:
    """Cosine similarity of the flattened tensors (1 = same direction)."""
    r, t = _check(ref, test)
    denom = (r.norm() * t.norm()).clamp(min=_TINY)
    return float((r @ t) / denom)


def histogram_kl(ref: torch.Tensor, test: torch.Tensor, bins: int = 256) -> float:
    """KL(P_ref ‖ P_test) between histograms over a shared range (smoothed, in nats)."""
    r, t = _check(ref, test)
    lo = float(torch.minimum(r.min(), t.min()))
    hi = float(torch.maximum(r.max(), t.max()))
    if hi - lo <= 0.0:
        return 0.0
    p = torch.histc(r, bins=bins, min=lo, max=hi) + 1e-6
    q = torch.histc(t, bins=bins, min=lo, max=hi) + 1e-6
    p, q = p / p.sum(), q / q.sum()
    return max(0.0, float((p * (p / q).log()).sum()))


def softmax_kl(ref_logits: torch.Tensor, test_logits: torch.Tensor) -> float:
    """Mean KL(softmax(ref) ‖ softmax(test)) over rows of ``[N, C]`` logits (nats)."""
    if ref_logits.shape != test_logits.shape:
        raise ValueError("shape mismatch")
    r = ref_logits.detach().double().reshape(-1, ref_logits.shape[-1])
    t = test_logits.detach().double().reshape(-1, test_logits.shape[-1])
    log_p = torch.log_softmax(r, dim=-1)
    log_q = torch.log_softmax(t, dim=-1)
    return max(0.0, float((log_p.exp() * (log_p - log_q)).sum(dim=-1).mean()))


def top1_agreement(ref_logits: torch.Tensor, test_logits: torch.Tensor) -> float:
    """Fraction of rows whose argmax matches (label-free task fidelity proxy)."""
    if ref_logits.shape != test_logits.shape:
        raise ValueError("shape mismatch")
    r = ref_logits.reshape(-1, ref_logits.shape[-1]).argmax(dim=-1)
    t = test_logits.reshape(-1, test_logits.shape[-1]).argmax(dim=-1)
    return float((r == t).double().mean())


def kurtosis(x: torch.Tensor) -> float:
    """Pearson kurtosis (normal distribution = 3, heavy tails > 3)."""
    v = _flat(x)
    centered = v - v.mean()
    var = centered.pow(2).mean()
    if float(var) <= 0.0:
        return 0.0
    return float(centered.pow(4).mean() / var.pow(2))


def outlier_ratio(x: torch.Tensor, q: float = 0.99) -> float:
    """``max|x| / quantile_q(|x|)``: how far the extreme value sits above the bulk."""
    a = _flat(x).abs()
    if a.numel() > (1 << 22):
        a = a[:: a.numel() // (1 << 22) + 1]
    bulk = float(torch.quantile(a, q))
    peak = float(a.max())
    if bulk <= 0.0:
        return 0.0 if peak <= 0.0 else float("inf")
    return peak / bulk


def channel_absmax(x: torch.Tensor, ch_axis: int) -> torch.Tensor:
    """Per-channel max |x| along ``ch_axis``."""
    return x.detach().abs().movedim(ch_axis, 0).reshape(x.shape[ch_axis], -1).amax(dim=1).float()


def channel_outlier_ratio(x: torch.Tensor, ch_axis: int) -> float:
    """``max_c(max|x_c|) / median_c(max|x_c|)``: are a few channels dominating the range?"""
    cmax = channel_absmax(x, ch_axis)
    med = float(cmax.median())
    peak = float(cmax.max())
    if med <= 0.0:
        return 0.0 if peak <= 0.0 else float("inf")
    return peak / med


def weight_range_utilization(weight: torch.Tensor) -> float:
    """Mean over output channels of ``max|W_c| / max|W|`` (1 = every channel uses the range).

    A low value means a per-tensor scale spends most of its integer levels on a few
    output channels, which is exactly when per-channel quantization helps.
    """
    w = weight.detach().abs().float().reshape(weight.shape[0], -1)
    peak = float(w.max())
    if peak <= 0.0:
        return 1.0
    return float((w.amax(dim=1) / peak).mean())
