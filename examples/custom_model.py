"""Profile your own PyTorch model with the Python API.

    python examples/custom_model.py

Swap ``build_model`` / ``calibration_batch`` for your network and a few hundred real inputs.
"""

from __future__ import annotations

import torch
from torch import nn

from quantscope.profiler import Profiler, parse_config
from quantscope.solver import MixedPrecisionPolicy, SolverProblem, solve_dp, verify_policy


def build_model() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(
        nn.Conv1d(8, 32, 5, padding=2),
        nn.GELU(),
        nn.Conv1d(32, 32, 5, padding=2),
        nn.GELU(),
        nn.Flatten(),
        nn.Linear(32 * 64, 128),
        nn.LayerNorm(128),
        nn.Linear(128, 5),
    ).eval()


def calibration_batch(n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    signal = torch.randn(n, 8, 64, generator=g).cumsum(dim=-1) / 8  # random-walk sensor traces
    signal[:, 0] *= 25  # one badly scaled channel, as in real telemetry
    return signal


def main() -> None:
    model = build_model()
    profiler = Profiler(
        model, calibration_batch(128, 0), calibration_batch(256, 1), model_name="tcn"
    )

    configs = [parse_config(c) for c in ("W4A8", "W8A8", "FP16", "W8A8+SQ0.5")]
    profile = profiler.profile(configs)

    print("Most sensitive layers at W4A8:")
    for name, db in profile.most_sensitive("W4A8", k=3):
        print(f"  {name:<4} {db:6.1f} dB")

    problem = SolverProblem.from_profile(profile, ["W4A8", "W8A8", "W8A8+SQ0.5", "FP16"])
    assignment = solve_dp(problem, problem.budget_for_ratio(6.0))
    policy = MixedPrecisionPolicy.from_assignment(assignment, profile)
    print(f"\nPolicy at {assignment.compression_ratio:.2f}x: {assignment.choice}")

    for name, metrics in verify_policy(profiler, policy).items():
        print(f"  {name:<14} SQNR {metrics.sqnr:5.1f} dB   top-1 agreement {metrics.top1:.3f}")


if __name__ == "__main__":
    main()
