import json
from pathlib import Path

import pytest

from quantscope.benchmarks import run_benchmark
from quantscope.profiler import ProfileResult
from quantscope.report import build_report, generate_figures
from quantscope.solver import MixedPrecisionPolicy, SolverProblem, solve_dp


def test_report_from_profile_only(transformer_profile: ProfileResult, tmp_path: Path) -> None:
    figs = generate_figures(transformer_profile, tmp_path / "figs")
    assert "pareto_frontier" not in figs
    assert {"layer_sensitivity_heatmap", "outlier_kurtosis_spectrum"} <= set(figs)
    out = build_report(transformer_profile, tmp_path / "report.html", figures=figs)
    text = out.read_text()
    assert text.startswith("<!doctype html>")
    assert "data:image/png;base64," in text
    assert "blocks.0.qkv" in text
    assert "http://" not in text and "https://" not in text  # fully self-contained
    assert "Download JSON" not in text


def test_report_with_policy_and_targets(tmp_path: Path) -> None:
    result = run_benchmark("mlp", small=True, target_ratios=(5.0,), frontier_points=4)
    data = result.to_dict()
    figs = generate_figures(result.profile, tmp_path, benchmark=data)
    assert "pareto_frontier" in figs and figs["pareto_frontier"].exists()
    out = build_report(
        result.profile, tmp_path / "r.html", figs, policy=result.policy, targets=data["targets"]
    )
    text = out.read_text()
    assert "Download YAML" in text and "quantscope_policy" in text
    assert "Solved budgets" in text
    assert text.count("<figure>") == len(figs)


def test_report_policy_json_is_valid(transformer_profile: ProfileResult, tmp_path: Path) -> None:
    problem = SolverProblem.from_profile(transformer_profile)
    policy = MixedPrecisionPolicy.from_assignment(
        solve_dp(problem, problem.budget_for_ratio(4.0)), transformer_profile
    )
    text = build_report(transformer_profile, tmp_path / "x.html", policy=policy).read_text()
    start = text.index('id="policy-json">') + len('id="policy-json">')
    payload = text[start : text.index("</script>", start)]
    import html

    data = json.loads(html.unescape(payload))
    assert data["quantscope_policy"] == 1
    assert set(data["layers"]) == set(transformer_profile.layer_names)


@pytest.mark.parametrize("title", [None, "My <model> report"])
def test_report_title_is_escaped(
    transformer_profile: ProfileResult, tmp_path: Path, title: str | None
) -> None:
    text = build_report(transformer_profile, tmp_path / "t.html", title=title).read_text()
    assert "<model>" not in text
