"""Reproducible end-to-end experiments: profile, solve and verify on built-in models."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .models import build_benchmark
from .profiler import OutputMetrics, Profiler, ProfileResult, parse_config
from .solver import (
    Assignment,
    MixedPrecisionPolicy,
    SolverProblem,
    pareto_frontier,
    solve_dp,
    solve_greedy,
)

PROFILE_CONFIGS = (
    "W8A8",
    "W8A8+SQ0.5",
    "W6A8",
    "W4A8",
    "W4A8-pt",
    "W4A8+SQ0.5",
    "FP16",
)
PLAIN_OPTIONS = ("W4A8", "W6A8", "W8A8", "FP16")
SMOOTH_OPTIONS = ("W4A8", "W4A8+SQ0.5", "W6A8", "W8A8", "W8A8+SQ0.5", "FP16")
TARGET_RATIOS = (3.0, 4.0, 5.0, 6.0, 7.0)
SQ_ALPHAS = (0.0, 0.25, 0.5, 0.75, 0.9)


@dataclass
class SolvedPoint:
    """A solver assignment together with its measured end-to-end fidelity."""

    method: str
    options: str
    compression_ratio: float
    avg_bits: float
    predicted_sqnr: float
    measured: OutputMetrics
    counts: dict[str, int]
    high_precision_layer_frac: float
    high_precision_param_frac: float


@dataclass
class BenchmarkResult:
    benchmark: str
    description: str
    profile: ProfileResult
    smoothquant_sweep: dict[str, dict[str, float]]
    frontier: dict[str, list[SolvedPoint]]
    targets: list[SolvedPoint]
    policy: MixedPrecisionPolicy
    seconds: float
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark": self.benchmark,
            "description": self.description,
            "seconds": round(self.seconds, 2),
            "profile": self.profile.to_dict(),
            "smoothquant_sweep": self.smoothquant_sweep,
            "frontier": {k: [asdict(p) for p in v] for k, v in self.frontier.items()},
            "targets": [asdict(p) for p in self.targets],
            "policy": self.policy.to_dict(),
            "extra": self.extra,
        }

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2))
        return p

    def summary(self) -> dict[str, Any]:
        """Headline numbers (used by the README table and the CLI)."""
        uni = self.profile.uniform
        at5 = next((t for t in self.targets if t.compression_ratio >= 4.95), None)
        return {
            "benchmark": self.benchmark,
            "layers": len(self.profile.layers),
            "params": self.profile.total_params,
            "uniform_w8a8_sqnr": uni["W8A8"].sqnr if "W8A8" in uni else None,
            "uniform_w4a8_sqnr": uni["W4A8"].sqnr if "W4A8" in uni else None,
            "mixed_5x_sqnr": at5.measured.sqnr if at5 else None,
            "mixed_5x_options": at5.counts if at5 else None,
        }


def _high_precision_fracs(a: Assignment, problem: SolverProblem) -> tuple[float, float]:
    bits = dict(zip(problem.options, problem.bits, strict=True))
    params = dict(zip(problem.layers, problem.params, strict=True))
    hp = [n for n, o in a.choice.items() if bits[o] >= 8]
    return len(hp) / len(a.choice), sum(params[n] for n in hp) / problem.total_params


def _measure(
    profiler: Profiler,
    profile: ProfileResult,
    problem: SolverProblem,
    a: Assignment,
    options_name: str,
) -> SolvedPoint:
    configs = {name: profile.config(opt) for name, opt in a.choice.items()}
    measured = profiler.evaluate(configs)
    layer_frac, param_frac = _high_precision_fracs(a, problem)
    return SolvedPoint(
        method=a.method,
        options=options_name,
        compression_ratio=a.compression_ratio,
        avg_bits=a.avg_bits,
        predicted_sqnr=a.predicted_sqnr,
        measured=measured,
        counts=a.counts(),
        high_precision_layer_frac=layer_frac,
        high_precision_param_frac=param_frac,
    )


def run_benchmark(
    name: str,
    seed: int = 0,
    small: bool = False,
    target_ratios: Sequence[float] = TARGET_RATIOS,
    frontier_points: int = 24,
    policy_ratio: float = 5.0,
) -> BenchmarkResult:
    """Profile a built-in model, solve mixed precision and verify every solution."""
    start = time.perf_counter()
    setup = build_benchmark(name, seed=seed, small=small)
    profiler = Profiler(setup.model, setup.calib, setup.eval, model_name=name)
    configs = [parse_config(c) for c in PROFILE_CONFIGS]
    profile = profiler.profile(configs, cumulative=["W4A8", "W8A8"])
    profile.extra["description"] = setup.description
    sweep = profiler.smoothquant_sweep(parse_config("W8A8"), alphas=SQ_ALPHAS)

    problems = {
        "plain": SolverProblem.from_profile(profile, PLAIN_OPTIONS),
        "smoothquant": SolverProblem.from_profile(profile, SMOOTH_OPTIONS),
    }
    frontier: dict[str, list[SolvedPoint]] = {}
    for key, problem in problems.items():
        points = pareto_frontier(problem, n_points=frontier_points)
        frontier[key] = [_measure(profiler, profile, problem, a, key) for a in points]

    targets: list[SolvedPoint] = []
    policy: MixedPrecisionPolicy | None = None
    for key, problem in problems.items():
        for ratio in target_ratios:
            budget = problem.budget_for_ratio(ratio)
            for a in (solve_dp(problem, budget), solve_greedy(problem, budget)):
                targets.append(_measure(profiler, profile, problem, a, key))
                if key == "smoothquant" and a.method == "dp" and ratio == policy_ratio:
                    policy = MixedPrecisionPolicy.from_assignment(
                        a,
                        profile,
                        {"model": name, "target_compression_ratio": ratio, "options": key},
                    )
    if policy is None:
        problem = problems["smoothquant"]
        a = solve_dp(problem, problem.budget_for_ratio(policy_ratio))
        policy = MixedPrecisionPolicy.from_assignment(a, profile, {"model": name})
    policy.metadata["measured_output_sqnr_db"] = round(
        profiler.evaluate(policy.to_configs()).sqnr, 3
    )
    return BenchmarkResult(
        benchmark=name,
        description=setup.description,
        profile=profile,
        smoothquant_sweep=sweep,
        frontier=frontier,
        targets=targets,
        policy=policy,
        seconds=time.perf_counter() - start,
    )
