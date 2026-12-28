import json
from pathlib import Path

import pytest
import yaml

from quantscope import __version__
from quantscope.cli import build_parser, load_model, main
from quantscope.profiler import ProfileResult
from quantscope.solver import MixedPrecisionPolicy


@pytest.fixture(scope="module")
def profile_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("cli") / "profile.json"
    code = main(
        [
            "profile",
            "--model",
            "transformer",
            "--small",
            "--configs",
            "W8A8,FP16,W4A8",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    return out


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["--version"])
    assert __version__ in capsys.readouterr().out


def test_parser_requires_command() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_profile_command(profile_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    profile = ProfileResult.load(profile_path)
    assert profile.labels == ["W8A8", "FP16", "W4A8"]
    assert profile.extra["model_spec"] == "transformer"
    assert list(profile.cumulative) == ["W8A8"]


def test_profile_prints_ranking(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        [
            "profile",
            "--model",
            "mlp",
            "--small",
            "--configs",
            "W8A8,W4A8",
            "--no-cumulative",
            "--top",
            "2",
            "--out",
            str(tmp_path / "p.json"),
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "Most sensitive layers under W4A8" in out
    assert ProfileResult.load(tmp_path / "p.json").cumulative == {}


@pytest.mark.parametrize("method", ["dp", "greedy"])
def test_solve_command(profile_path: Path, tmp_path: Path, method: str) -> None:
    policy_path = tmp_path / f"policy-{method}.yaml"
    frontier = tmp_path / "frontier.json"
    code = main(
        [
            "solve",
            "--profile",
            str(profile_path),
            "--target-ratio",
            "5",
            "--method",
            method,
            "--out",
            str(policy_path),
            "--frontier",
            str(frontier),
        ]
    )
    assert code == 0
    policy = MixedPrecisionPolicy.load(policy_path)
    assert policy.metadata["compression_ratio_vs_fp32"] >= 5.0
    assert policy.metadata["solver"] == method
    raw = yaml.safe_load(policy_path.read_text())
    assert raw["layers"]["head"]["weight_bits"] in (4, 8, 16)
    points = json.loads(frontier.read_text())
    assert points[0]["avg_bits"] <= points[-1]["avg_bits"]


def test_solve_avg_bits(profile_path: Path, tmp_path: Path) -> None:
    out = tmp_path / "p.json"
    assert (
        main(["solve", "--profile", str(profile_path), "--avg-bits", "6", "--out", str(out)]) == 0
    )
    assert MixedPrecisionPolicy.load(out).metadata["avg_weight_bits"] <= 6.0


def test_solve_infeasible_budget_is_reported(
    profile_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        [
            "solve",
            "--profile",
            str(profile_path),
            "--target-ratio",
            "20",
            "--out",
            str(tmp_path / "x.yaml"),
        ]
    )
    assert code == 2
    assert "budget" in capsys.readouterr().err


def test_compare_command(
    profile_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    policy = tmp_path / "policy.yaml"
    main(["solve", "--profile", str(profile_path), "--target-ratio", "4", "--out", str(policy)])
    capsys.readouterr()
    code = main(["compare", "--model", "transformer", "--small", "--policy", str(policy)])
    out = capsys.readouterr().out
    assert code == 0
    assert "uniform W8A8" in out and "uniform W4A8" in out and "policy.yaml" in out


def test_compare_rejects_foreign_policy(profile_path: Path, tmp_path: Path) -> None:
    policy = tmp_path / "policy.json"
    main(["solve", "--profile", str(profile_path), "--out", str(policy)])
    with pytest.raises(SystemExit, match="not in the model"):
        main(["compare", "--model", "mlp", "--small", "--policy", str(policy)])


def test_report_command(profile_path: Path, tmp_path: Path) -> None:
    policy = tmp_path / "policy.yaml"
    main(["solve", "--profile", str(profile_path), "--out", str(policy)])
    out = tmp_path / "r" / "report.html"
    assert (
        main(["report", "--profile", str(profile_path), "--policy", str(policy), "--out", str(out)])
        == 0
    )
    assert out.exists() and (tmp_path / "r" / "figures" / "error_propagation.png").exists()


def test_demo_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "demo"
    assert main(["demo", "--model", "mlp", "--small", "--out", str(out)]) == 0
    for name in ("benchmark.json", "profile.json", "policy.yaml", "report.html"):
        assert (out / name).exists(), name
    figures = {p.name for p in (out / "figures").glob("*.png")}
    assert {
        "layer_sensitivity_heatmap.png",
        "pareto_frontier.png",
        "outlier_kurtosis_spectrum.png",
    } <= figures
    stdout = capsys.readouterr().out
    assert "mixed smoothquant" in stdout
    # the demo artifacts feed straight back into the CLI
    assert (
        main(
            [
                "report",
                "--profile",
                str(out / "profile.json"),
                "--benchmark",
                str(out / "benchmark.json"),
                "--out",
                str(tmp_path / "again.html"),
            ]
        )
        == 0
    )


FACTORY = """
import torch
from torch import nn

def bare():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(6, 16), nn.ReLU(), nn.Linear(16, 3))

def with_data():
    torch.manual_seed(0)
    return bare(), torch.randn(20, 6)

def broken():
    return 42
"""


def test_custom_model_factories(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    f = tmp_path / "mymodels.py"
    f.write_text(FACTORY)
    loaded = load_model(f"{f}:with_data")
    assert loaded.name == "with_data" and loaded.calib.shape == (20, 6)  # type: ignore[union-attr]
    bare = load_model(f"{f}:bare", input_shape=(8, 6))
    assert bare.calib.shape == (8, 6)  # type: ignore[union-attr]
    with pytest.raises(ValueError, match="input-shape"):
        load_model(f"{f}:bare")
    with pytest.raises(TypeError):
        load_model(f"{f}:broken")
    with pytest.raises(ValueError):
        load_model("no_colon_here")
    code = main(
        [
            "profile",
            "--model",
            f"{f}:bare",
            "--input-shape",
            "16,6",
            "--configs",
            "W8A8,W4A8",
            "--out",
            str(tmp_path / "p.json"),
        ]
    )
    assert code == 0
    assert main(["profile", "--model", f"{f}:bare", "--out", str(tmp_path / "q.json")]) == 2
    assert "input-shape" in capsys.readouterr().err
