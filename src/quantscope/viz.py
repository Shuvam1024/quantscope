"""Publication-quality matplotlib figures for profiles and benchmarks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from .profiler import ProfileResult

INK = "#1b1f2a"
MUTED = "#6b7280"
GRID = "#e5e7eb"
PAPER = "#fbfbfd"
ACCENT = "#4f46e5"  # indigo
HOT = "#e11d48"  # rose
TEAL = "#0d9488"
AMBER = "#d97706"
PALETTE = [ACCENT, HOT, TEAL, AMBER, "#7c3aed", "#0284c7", "#65a30d"]

SQNR_CMAP = LinearSegmentedColormap.from_list(
    "quantscope", ["#7f1d1d", "#e11d48", "#f59e0b", "#fde68a", "#5eead4", "#0d9488", "#134e4a"]
)

DEFAULT_HEATMAP_CONFIGS = ("W8A8", "W8A8+SQ0.5", "W6A8", "W4A8", "W4A8-pt", "W4A8+SQ0.5")


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": PAPER,
            "axes.facecolor": PAPER,
            "savefig.facecolor": PAPER,
            "axes.edgecolor": "#c7cbd4",
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.titleweight": "bold",
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.grid": False,
            "grid.color": GRID,
            "font.family": "DejaVu Sans",
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _save(fig: Figure, path: str | Path | None) -> Figure:
    if path is not None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=160, bbox_inches="tight")
        plt.close(fig)
    return fig


def _layer_labels(profile: ProfileResult) -> list[str]:
    return [f"{s.name}  ◆" if s.norm_fed else s.name for s in profile.layers]


def plot_sensitivity_heatmap(
    profile: ProfileResult,
    path: str | Path | None = None,
    configs: Sequence[str] | None = None,
) -> Figure:
    """Per-layer isolation SQNR and local cosine similarity across configurations."""
    _style()
    labels = [c for c in (configs or DEFAULT_HEATMAP_CONFIGS) if c in profile.isolation]
    if not labels:
        labels = list(profile.isolation)[:6]
    if not labels:
        raise ValueError("profile has no isolation results to plot")
    names = profile.layer_names
    sq = np.array([[profile.isolation[c][n].sqnr for c in labels] for n in names])
    cos = np.array([[profile.local[c][n].cosine for c in labels] for n in names])

    # adapt the cosine colour range so small differences stay visible
    cos_floor = float(min(0.99, np.floor(np.nanmin(cos) * 100) / 100))
    height = max(3.2, 0.34 * len(names) + 1.6)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, height), gridspec_kw={"wspace": 0.08})
    panels: list[tuple[Any, np.ndarray, str, str, float, float]] = [
        (axes[0], sq, "Isolation sensitivity: model-output SQNR (dB)", "{:.0f}", 0.0, 60.0),
        (axes[1], cos, "Layer-local cosine similarity", "{:.3f}", cos_floor, 1.0),
    ]
    for ax, data, title, fmt, vmin, vmax in panels:
        clipped = np.clip(data, vmin, vmax)
        im = ax.imshow(clipped, cmap=SQNR_CMAP, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
        ax.set_title(title, loc="left")
        for (i, j), v in np.ndenumerate(data):
            frac = (np.clip(v, vmin, vmax) - vmin) / (vmax - vmin)
            color = "white" if frac < 0.3 or frac > 0.85 else INK
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7.5, color=color)
        cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cbar.outline.set_visible(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_yticks(range(len(names)), _layer_labels(profile))
    axes[1].set_yticks([])
    fig.suptitle(
        f"{profile.model_name}: where does quantization error come from?",
        x=0.125,
        y=0.88 + 0.6 / height,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.125,
        -0.02,
        "◆ = input comes straight from a normalization layer.  Isolation = only this layer "
        "quantized, error measured at the model output.",
        fontsize=8,
        color=MUTED,
    )
    return _save(fig, path)


def plot_outlier_spectrum(
    profile: ProfileResult,
    path: str | Path | None = None,
    sweep: Mapping[str, Mapping[str, float]] | None = None,
    base: str = "W8A8",
    smoothed: str = "W8A8+SQ0.5",
) -> Figure:
    """Activation outlier diagnostics and how much SmoothQuant rescues them."""
    _style()
    layers = profile.layers
    names = [s.name for s in layers]
    x = np.arange(len(layers))
    ch_ratio = np.array([max(s.act_channel_ratio, 1e-3) for s in layers])
    kurt = np.array([max(s.act_kurtosis, 1e-3) for s in layers])
    colors = [HOT if s.norm_fed else ACCENT for s in layers]

    n_panels = 3 if sweep else 2
    fig = plt.figure(figsize=(14.5 if sweep else 11.5, 4.6))
    grid = fig.add_gridspec(1, n_panels, width_ratios=[1.6, 1.0, 0.8][:n_panels], wspace=0.55)

    ax = fig.add_subplot(grid[0])
    ax.bar(x, ch_ratio, color=colors, width=0.72, zorder=2)
    ax.set_yscale("log")
    ax.set_ylabel("channel outlier ratio  max_c / median_c")
    ax.set_xticks(x, names, rotation=60, ha="right", fontsize=7.5)
    ax.grid(axis="y", which="major", zorder=0)
    ax.set_title("Activation outlier spectrum", loc="left")
    ax2 = ax.twinx()
    ax2.plot(x, kurt, "o", color=INK, ms=4.5, label="kurtosis", zorder=3)
    ax2.set_yscale("log")
    ax2.set_ylabel("activation kurtosis (normal = 3)", color=MUTED)
    ax2.spines["right"].set_visible(True)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=HOT, label="norm-fed input"),
        plt.Rectangle((0, 0), 1, 1, color=ACCENT, label="other input"),
        plt.Line2D([], [], marker="o", ls="", color=INK, label="kurtosis"),
    ]
    ax.legend(handles=handles, loc="upper right")

    ax = fig.add_subplot(grid[1])
    if base in profile.local:
        act_plain = np.array([profile.local[base][n].act_sqnr for n in names])
        ax.scatter(ch_ratio, act_plain, c=colors, s=38, zorder=3, label=f"{base} (per-tensor act)")
        if smoothed in profile.local:
            act_sq = np.array([profile.local[smoothed][n].act_sqnr for n in names])
            for xi, a, b in zip(ch_ratio, act_plain, act_sq, strict=True):
                if b - a > 1.0:
                    ax.annotate(
                        "",
                        xy=(xi, b),
                        xytext=(xi, a),
                        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.2},
                    )
            ax.scatter(ch_ratio, act_sq, marker="D", s=26, color=TEAL, zorder=3, label=smoothed)
        ax.set_xscale("log")
        ax.set_xlabel("channel outlier ratio")
        ax.set_ylabel("INT8 activation SQNR (dB)")
        ax.grid(which="major")
        ax.legend(loc="lower left")
    ax.set_title("Outliers vs. activation error", loc="left")

    if sweep:
        ax = fig.add_subplot(grid[2])
        alphas = [k for k in sweep if k != "none"]
        vals = [sweep[k]["__model__"] for k in alphas]
        ax.plot([float(a) for a in alphas], vals, "-o", color=TEAL, lw=2, ms=5, label="SmoothQuant")
        if "none" in sweep:
            ax.axhline(sweep["none"]["__model__"], color=HOT, ls="--", lw=1.4, label="no smoothing")
        ax.set_xlabel("migration strength α")
        ax.set_ylabel("model-output SQNR (dB), uniform W8A8")
        ax.grid(which="major")
        ax.legend(loc="center right")
        ax.set_title("SmoothQuant α sweep", loc="left")

    fig.suptitle(
        f"{profile.model_name}: activation outliers and smoothing",
        x=0.125,
        y=1.02,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=INK,
    )
    return _save(fig, path)


def plot_pareto_frontier(
    curves: Mapping[str, Sequence[tuple[float, float]]],
    uniform: Mapping[str, tuple[float, float]],
    path: str | Path | None = None,
    predicted: Mapping[str, Sequence[tuple[float, float]]] | None = None,
    title: str = "Compression vs. fidelity",
    ylabel: str = "model-output SQNR (dB), measured",
) -> Figure:
    """Compression ratio vs. output SQNR: uniform PTQ points vs. mixed-precision curves."""
    _style()
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    for i, (name, pts) in enumerate(curves.items()):
        if not pts:
            continue
        pts_sorted = sorted(pts)
        color = PALETTE[(i * 2) % len(PALETTE)]
        xs, ys = zip(*pts_sorted, strict=True)
        ax.plot(xs, ys, "-o", color=color, lw=2.2, ms=4, label=name, zorder=3)
        if predicted and name in predicted and predicted[name]:
            pxs, pys = zip(*sorted(predicted[name]), strict=True)
            ax.plot(pxs, pys, ":", color=color, lw=1.4, alpha=0.8, zorder=2)
    for name, (ratio, db) in uniform.items():
        ax.scatter([ratio], [db], s=70, marker="s", color=HOT, edgecolor="white", zorder=4)
        ax.annotate(
            f"uniform {name}",
            (ratio, db),
            textcoords="offset points",
            xytext=(6, -12),
            fontsize=8,
            color=HOT,
        )
    ax.scatter([], [], s=60, marker="s", color=HOT, label="uniform PTQ")
    if predicted:
        ax.plot([], [], ":", color=MUTED, label="predicted (additive noise model)")
    ax.set_xlabel("weight compression vs. FP32  (×)")
    ax.set_ylabel(ylabel)
    ax.grid(which="major")
    ax.set_title(title, loc="left", fontsize=13)
    ax.legend(loc="upper right")
    return _save(fig, path)


def plot_error_propagation(profile: ProfileResult, path: str | Path | None = None) -> Figure:
    """Cumulative (layers 1..i) vs. isolation (layer i only) model-output SQNR."""
    _style()
    if not profile.cumulative:
        raise ValueError("profile has no cumulative results")
    names = profile.layer_names
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    for i, (label, curve) in enumerate(profile.cumulative.items()):
        color = PALETTE[i % len(PALETTE)]
        cum = [m.sqnr for m in curve]
        ax.plot(x, cum, "-o", color=color, lw=2, ms=4, label=f"{label} cumulative")
        if label in profile.isolation:
            iso = [profile.isolation[label][n].sqnr for n in names]
            ax.plot(x, iso, ":", color=color, lw=1.3, label=f"{label} isolation")
    ax.set_xticks(x, names, rotation=60, ha="right", fontsize=7.5)
    ax.set_ylabel("model-output SQNR (dB)")
    ax.grid(which="major")
    ax.legend(loc="upper right", ncol=2)
    ax.set_title(f"{profile.model_name}: error propagation through the network", loc="left")
    return _save(fig, path)


def benchmark_curves(
    result: Mapping[str, Any],
) -> tuple[
    dict[str, list[tuple[float, float]]],
    dict[str, list[tuple[float, float]]],
    dict[str, tuple[float, float]],
]:
    """Extract measured/predicted frontier curves and uniform points from a benchmark dict."""
    names = {
        "plain": "QuantScope mixed precision (W4/W6/W8/FP16)",
        "smoothquant": "QuantScope mixed precision + SmoothQuant options",
    }
    measured: dict[str, list[tuple[float, float]]] = {}
    predicted: dict[str, list[tuple[float, float]]] = {}
    for key, points in result["frontier"].items():
        label = names.get(key, key)
        measured[label] = [(p["compression_ratio"], p["measured"]["sqnr"]) for p in points]
        predicted[label] = [(p["compression_ratio"], p["predicted_sqnr"]) for p in points]
    bits = {"W8A8": 8, "W6A8": 6, "W4A8": 4, "FP16": 16, "W8A8+SQ0.5": 8, "W4A8+SQ0.5": 4}
    uniform = {
        k: (32.0 / bits[k], v["sqnr"]) for k, v in result["profile"]["uniform"].items() if k in bits
    }
    return measured, predicted, uniform
