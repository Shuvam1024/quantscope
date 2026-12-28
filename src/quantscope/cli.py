"""Command-line interface: ``quantscope profile | solve | compare | report | demo | onnx-*``."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from . import __version__
from .models import BENCHMARKS, build_benchmark
from .profiler import Inputs, Profiler, ProfileResult, parse_config
from .solver import (
    DEFAULT_OPTIONS,
    MixedPrecisionPolicy,
    SolverProblem,
    pareto_frontier,
    solve_dp,
    solve_greedy,
)


@dataclass
class LoadedModel:
    name: str
    model: nn.Module
    calib: Inputs
    eval: Inputs
    description: str = ""


def _split(text: str) -> list[str]:
    return [t.strip() for t in text.split(",") if t.strip()]


def _shape(text: str) -> tuple[int, ...]:
    try:
        return tuple(int(t) for t in _split(text))
    except ValueError:
        raise argparse.ArgumentTypeError(f"bad shape {text!r}; expected e.g. 32,3,32,32") from None


def _import_factory(spec: str) -> Any:
    target, _, attr = spec.rpartition(":")
    if not target or not attr:
        raise ValueError(f"model spec {spec!r} must look like 'package.module:factory'")
    if target.endswith(".py"):
        file_spec = importlib.util.spec_from_file_location(Path(target).stem, target)
        if file_spec is None or file_spec.loader is None:
            raise ImportError(f"cannot load {target}")
        module = importlib.util.module_from_spec(file_spec)
        file_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(target)
    return getattr(module, attr)


def load_model(
    spec: str,
    seed: int = 0,
    small: bool = False,
    input_shape: tuple[int, ...] | None = None,
) -> LoadedModel:
    """Load a built-in benchmark or a user factory (``pkg.module:fn`` / ``file.py:fn``).

    A factory may return a module, ``(module, inputs)`` or ``(module, calib, eval)``. When it
    returns only a module, ``input_shape`` is required and Gaussian inputs are generated.
    """
    if spec in BENCHMARKS:
        setup = build_benchmark(spec, seed=seed, small=small)
        return LoadedModel(spec, setup.model, setup.calib, setup.eval, setup.description)
    out = _import_factory(spec)()
    name = spec.rpartition(":")[2]
    if isinstance(out, tuple):
        model, *data = out
        calib = data[0]
        evals = data[1] if len(data) > 1 else data[0]
        return LoadedModel(name, model, calib, evals)
    if not isinstance(out, nn.Module):
        raise TypeError("factory must return an nn.Module or a (module, inputs...) tuple")
    if input_shape is None:
        raise ValueError("--input-shape is required when the factory returns only a module")
    gen = torch.Generator().manual_seed(seed)
    calib = torch.randn(input_shape, generator=gen)
    evals = torch.randn(input_shape, generator=gen)
    return LoadedModel(name, out, calib, evals)


def _table(rows: Sequence[Sequence[Any]], header: Sequence[str]) -> str:
    cells = [[str(h) for h in header]] + [[_cell(v) for v in row] for row in rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(header))]
    lines = []
    for n, row in enumerate(cells):
        lines.append(
            "  ".join(
                c.ljust(w) if i == 0 else c.rjust(w)
                for i, (c, w) in enumerate(zip(row, widths, strict=True))
            )
        )
        if n == 0:
            lines.append("  ".join("-" * w for w in widths))
    return "\n".join(lines)


def _cell(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.2f}"
    return "-" if v is None else str(v)


# --------------------------------------------------------------------------- commands


def cmd_profile(args: argparse.Namespace) -> int:
    loaded = load_model(args.model, args.seed, args.small, args.input_shape)
    profiler = Profiler(
        loaded.model, loaded.calib, loaded.eval, model_name=loaded.name, max_samples=args.samples
    )
    configs = [parse_config(c) for c in _split(args.configs)]
    cumulative: list[str] | bool = [] if args.no_cumulative else [configs[0].label]
    result = profiler.profile(configs, cumulative=cumulative)
    if loaded.description:
        result.extra["description"] = loaded.description
    result.extra["model_spec"] = args.model
    result.extra["seed"] = args.seed
    result.extra["small"] = args.small
    result.save(args.out)
    worst = configs[-1].label if args.rank_by is None else args.rank_by
    rows = []
    for name, db in result.most_sensitive(worst, k=args.top):
        s = next(layer for layer in result.layers if layer.name == name)
        rows.append([name, s.kind, s.n_params, db, s.act_channel_ratio, s.act_kurtosis])
    print(f"Profiled {len(result.layers)} layers of {loaded.name} -> {args.out}")
    print(
        "Uniform model-output SQNR (dB): "
        + ", ".join(f"{k} {v.sqnr:.1f}" for k, v in result.uniform.items())
    )
    print(f"\nMost sensitive layers under {worst} (isolation):")
    print(_table(rows, ["layer", "type", "params", "SQNR dB", "chan ratio", "kurtosis"]))
    return 0


def _budget(problem: SolverProblem, args: argparse.Namespace) -> float:
    if args.avg_bits is not None:
        return problem.budget_for_avg_bits(args.avg_bits)
    return problem.budget_for_ratio(args.target_ratio)


def cmd_solve(args: argparse.Namespace) -> int:
    profile = ProfileResult.load(args.profile)
    problem = SolverProblem.from_profile(profile, _split(args.options))
    budget = _budget(problem, args)
    solver = solve_dp if args.method == "dp" else solve_greedy
    a = solver(problem, budget)
    meta = {"profile": str(args.profile), "model": profile.model_name}
    policy = MixedPrecisionPolicy.from_assignment(a, profile, meta)
    policy.save(args.out)
    print(
        f"{args.method}: {a.compression_ratio:.2f}x vs FP32, {a.avg_bits:.2f} avg bits, "
        f"predicted output SQNR {a.predicted_sqnr:.1f} dB -> {args.out}"
    )
    counts = ", ".join(f"{k}: {v}" for k, v in sorted(a.counts().items()))
    print(f"layers per option: {counts}")
    if args.frontier:
        points = pareto_frontier(problem, n_points=args.frontier_points)
        rows = [[p.compression_ratio, p.avg_bits, p.predicted_sqnr] for p in points]
        Path(args.frontier).write_text(
            json.dumps(
                [
                    {
                        "compression_ratio": p.compression_ratio,
                        "avg_bits": p.avg_bits,
                        "predicted_sqnr": p.predicted_sqnr,
                        "choice": p.choice,
                    }
                    for p in points
                ],
                indent=2,
            )
        )
        print(f"\nPareto frontier ({len(points)} points) -> {args.frontier}")
        print(_table(rows, ["ratio", "avg bits", "pred SQNR"]))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    loaded = load_model(args.model, args.seed, args.small, args.input_shape)
    profiler = Profiler(loaded.model, loaded.calib, loaded.eval, model_name=loaded.name)
    params = {i.name: i.n_params for i in profiler.layers}
    total = sum(params.values())
    rows = []
    for label in _split(args.baselines):
        cfg = parse_config(label)
        m = profiler.evaluate(profiler.uniform(cfg))
        bits = cfg.weight.bits
        rows.append([f"uniform {label}", 32 / bits, bits, m.sqnr, m.cosine, m.top1])
    for path in args.policy:
        policy = MixedPrecisionPolicy.load(path)
        missing = set(policy.layers) - set(params)
        if missing:
            raise SystemExit(f"policy {path} has layers not in the model: {sorted(missing)[:5]}")
        m = profiler.evaluate(policy.to_configs())
        covered = sum(params[n] for n in policy.layers)
        bits_total = sum(params[n] * lp.weight_bits for n, lp in policy.layers.items())
        bits_total += 32 * (total - covered)
        rows.append(
            [Path(path).name, 32 * total / bits_total, bits_total / total, m.sqnr, m.cosine, m.top1]
        )
    print(_table(rows, ["config", "ratio", "avg bits", "SQNR dB", "cosine", "top-1"]))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from .report import build_report, generate_figures

    profile = ProfileResult.load(args.profile)
    bench = json.loads(Path(args.benchmark).read_text()) if args.benchmark else None
    policy = MixedPrecisionPolicy.load(args.policy) if args.policy else None
    out = Path(args.out)
    fig_dir = Path(args.figures_dir) if args.figures_dir else out.parent / "figures"
    figs = generate_figures(profile, fig_dir, benchmark=bench)
    build_report(profile, out, figs, policy=policy, targets=bench["targets"] if bench else None)
    print(f"report -> {out}  (figures in {fig_dir})")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    from .benchmarks import run_benchmark
    from .report import build_report, generate_figures

    out = Path(args.out)
    print(f"quantscope demo: profiling the built-in {args.model!r} model ...")
    result = run_benchmark(args.model, seed=args.seed, small=args.small)
    data = result.to_dict()
    result.save(out / "benchmark.json")
    result.profile.save(out / "profile.json")
    result.policy.save(out / "policy.yaml")
    figs = generate_figures(result.profile, out / "figures", benchmark=data)
    report = build_report(
        result.profile, out / "report.html", figs, policy=result.policy, targets=data["targets"]
    )
    uni = result.profile.uniform
    print(f"\n{result.description}  ({result.seconds:.1f}s)")
    rows: list[list[Any]] = [
        [f"uniform {k}", 32 / result.profile.config(k).weight.bits, v.sqnr, v.top1]
        for k, v in uni.items()
    ]
    for t in result.targets:
        if t.method == "dp":
            rows.append(
                [f"mixed {t.options}", t.compression_ratio, t.measured.sqnr, t.measured.top1]
            )
    print(_table(rows, ["config", "ratio", "SQNR dB", "top-1 agree"]))
    print(
        "\nMost sensitive layers (W4A8, isolation): "
        + ", ".join(f"{n} ({db:.1f} dB)" for n, db in result.profile.most_sensitive("W4A8", 3))
    )
    print(f"\npolicy  -> {out / 'policy.yaml'}\nreport  -> {report}")
    return 0


def cmd_onnx_export(args: argparse.Namespace) -> int:
    from .onnx_tools import export_onnx

    loaded = load_model(args.model, args.seed, args.small, args.input_shape)
    example = loaded.calib[:1] if isinstance(loaded.calib, torch.Tensor) else loaded.calib
    print(f"exported -> {export_onnx(loaded.model, example, args.out)}")
    return 0


def cmd_onnx_inspect(args: argparse.Namespace) -> int:
    from .onnx_tools import inspect_onnx

    bits = [int(b) for b in _split(args.bits)]
    reports = inspect_onnx(args.path, bits=bits)
    keys = [f"int{b}-{g}" for b in bits for g in ("pt", "pc")]
    rows = [
        [r.name, "/".join(r.consumers) or "-", r.n_params, r.kurtosis, r.range_util]
        + [r.sqnr[k] for k in keys]
        for r in reports[: args.top]
    ]
    print(f"{len(reports)} weight tensors; most fragile first (weight SQNR in dB):")
    print(_table(rows, ["initializer", "op", "params", "kurtosis", "range util", *keys]))
    return 0


# --------------------------------------------------------------------------- parser


def _add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--model",
        default="transformer",
        help=f"built-in ({', '.join(sorted(BENCHMARKS))}) or 'pkg.module:factory' / 'file.py:fn'",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--small", action="store_true", help="use the reduced built-in model sizes")
    p.add_argument("--input-shape", type=_shape, default=None, help="e.g. 32,3,32,32")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quantscope",
        description="PTQ sensitivity microscope and mixed-precision solver for PyTorch.",
    )
    parser.add_argument("--version", action="version", version=f"quantscope {__version__}")
    parser.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("profile", help="per-layer sensitivity and outlier diagnostics")
    _add_model_args(p)
    p.add_argument(
        "--configs",
        default="W8A8,FP16,W8A8+SQ0.5,W4A8",
        help="comma-separated configs, e.g. W8A8,W4A8,W4A8-pt,W8A8+SQ0.5,FP16",
    )
    p.add_argument("--samples", type=int, default=64, help="calibration samples kept per layer")
    p.add_argument("--rank-by", default=None, help="config used to rank layers")
    p.add_argument("--top", type=int, default=8)
    p.add_argument("--no-cumulative", action="store_true")
    p.add_argument("--out", default="profile.json")
    p.set_defaults(func=cmd_profile)

    p = sub.add_parser("solve", help="mixed-precision assignment for a memory budget")
    p.add_argument("--profile", required=True)
    p.add_argument("--options", default=",".join(DEFAULT_OPTIONS))
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--target-ratio", type=float, default=5.0, help="compression vs FP32 weights (default 5)"
    )
    group.add_argument("--avg-bits", type=float, default=None)
    p.add_argument("--method", choices=("dp", "greedy"), default="dp")
    p.add_argument("--out", default="policy.yaml")
    p.add_argument("--frontier", default=None, help="also write the Pareto frontier (JSON)")
    p.add_argument("--frontier-points", type=int, default=20)
    p.set_defaults(func=cmd_solve)

    p = sub.add_parser("compare", help="verify policies end-to-end against uniform PTQ")
    _add_model_args(p)
    p.add_argument("--policy", action="append", default=[], help="policy file (repeatable)")
    p.add_argument("--baselines", default="W8A8,W4A8")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("report", help="self-contained HTML report")
    p.add_argument("--profile", required=True)
    p.add_argument("--policy", default=None)
    p.add_argument("--benchmark", default=None, help="benchmark.json from 'quantscope demo'")
    p.add_argument("--figures-dir", default=None)
    p.add_argument("--out", default="report.html")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("demo", help="end-to-end demo: profile, solve, verify, plot, report")
    p.add_argument("--model", default="transformer", choices=sorted(BENCHMARKS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--small", action="store_true")
    p.add_argument("--out", default="quantscope-demo")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("onnx-export", help="export a model to ONNX")
    _add_model_args(p)
    p.add_argument("--out", default="model.onnx")
    p.set_defaults(func=cmd_onnx_export)

    p = sub.add_parser("onnx-inspect", help="weight-only quantization fragility of an ONNX file")
    p.add_argument("path")
    p.add_argument("--bits", default="8,4")
    p.add_argument("--top", type=int, default=15)
    p.set_defaults(func=cmd_onnx_inspect)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    elif "OMP_NUM_THREADS" not in os.environ:
        # Oversubscribed thread pools make small-model CPU inference much slower.
        torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    try:
        return int(args.func(args))
    except (ValueError, KeyError, FileNotFoundError, ImportError, TypeError) as exc:
        print(f"quantscope: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
