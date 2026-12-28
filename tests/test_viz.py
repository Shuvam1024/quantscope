from pathlib import Path

import pytest
from matplotlib.figure import Figure

from quantscope import viz
from quantscope.benchmarks import run_benchmark
from quantscope.profiler import ProfileResult, make_config


def _is_png(path: Path) -> bool:
    return path.exists() and path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_heatmap(transformer_profile: ProfileResult, tmp_path: Path) -> None:
    out = tmp_path / "figs" / "heat.png"
    fig = viz.plot_sensitivity_heatmap(transformer_profile, out)
    assert isinstance(fig, Figure)
    assert _is_png(out)


def test_heatmap_falls_back_to_available_configs(transformer_profile: ProfileResult) -> None:
    fig = viz.plot_sensitivity_heatmap(transformer_profile, configs=["does-not-exist"])
    assert len(fig.axes) >= 2


def test_heatmap_requires_isolation() -> None:
    empty = ProfileResult(model_name="m", layers=[], configs=[make_config(8)])
    with pytest.raises(ValueError):
        viz.plot_sensitivity_heatmap(empty)


def test_outlier_spectrum(transformer_profile: ProfileResult, tmp_path: Path) -> None:
    sweep = {"none": {"__model__": 10.0}, "0.5": {"__model__": 20.0}, "0.75": {"__model__": 18.0}}
    out = tmp_path / "outliers.png"
    viz.plot_outlier_spectrum(transformer_profile, out, sweep=sweep)
    assert _is_png(out)
    fig = viz.plot_outlier_spectrum(transformer_profile)
    assert len(fig.axes) == 3  # bars + twin axis + scatter


def test_pareto_and_propagation(transformer_profile: ProfileResult, tmp_path: Path) -> None:
    curves = {"mixed": [(2.0, 60.0), (4.0, 30.0), (8.0, 5.0)]}
    viz.plot_pareto_frontier(
        curves, {"W8A8": (4.0, 10.0)}, tmp_path / "p.png", predicted={"mixed": [(4.0, 29.0)]}
    )
    viz.plot_error_propagation(transformer_profile, tmp_path / "e.png")
    assert _is_png(tmp_path / "p.png") and _is_png(tmp_path / "e.png")


def test_propagation_requires_cumulative() -> None:
    empty = ProfileResult(model_name="m", layers=[], configs=[make_config(8)])
    with pytest.raises(ValueError):
        viz.plot_error_propagation(empty)


def test_benchmark_curves_from_result() -> None:
    result = run_benchmark("mlp", small=True, target_ratios=(5.0,), frontier_points=4).to_dict()
    measured, predicted, uniform = viz.benchmark_curves(result)
    assert len(measured) == 2 and set(measured) == set(predicted)
    assert uniform["W8A8"][0] == pytest.approx(4.0)
    assert uniform["FP16"][0] == pytest.approx(2.0)
