from pathlib import Path

import pytest
import torch

from quantscope.cli import main
from quantscope.models import build_benchmark

pytest.importorskip("onnx")

from quantscope.onnx_tools import export_onnx, inspect_onnx


@pytest.fixture(scope="module")
def onnx_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    setup = build_benchmark("mlp", small=True)
    return export_onnx(setup.model, setup.calib[:1], tmp_path_factory.mktemp("onnx") / "m.onnx")


def test_export_creates_file(onnx_path: Path) -> None:
    assert onnx_path.exists() and onnx_path.stat().st_size > 1000


def test_inspect_reports_weights(onnx_path: Path) -> None:
    reports = inspect_onnx(onnx_path, bits=(8, 4))
    names = {r.name for r in reports}
    assert any("fc1" in n for n in names)
    assert all(len(r.shape) >= 2 for r in reports)
    for r in reports:
        assert r.sqnr["int8-pc"] > r.sqnr["int4-pc"]
        assert r.sqnr["int8-pc"] >= r.sqnr["int8-pt"] - 1e-6
    lows = [r.sqnr["int4-pc"] for r in reports]
    assert lows == sorted(lows)


def test_inspect_detects_outlier_rows(tmp_path: Path) -> None:
    lin = torch.nn.Linear(32, 32)
    with torch.no_grad():
        lin.weight[0] *= 100
    path = export_onnx(torch.nn.Sequential(lin), torch.randn(1, 32), tmp_path / "o.onnx")
    (r,) = inspect_onnx(path)
    assert r.range_util < 0.1
    assert r.sqnr["int4-pc"] > r.sqnr["int4-pt"]


def test_onnx_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "cli.onnx"
    assert main(["onnx-export", "--model", "resnet", "--small", "--out", str(out)]) == 0
    assert main(["onnx-inspect", str(out), "--bits", "8,4,3", "--top", "3"]) == 0
    text = capsys.readouterr().out
    assert "int3-pc" in text and "Conv" in text
