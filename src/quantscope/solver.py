"""Budget-constrained mixed-precision assignment and Pareto frontiers.

Each layer ``l`` picks one precision option ``o`` with weight bitwidth ``b_o`` and a
measured isolation error ``e[l, o]`` (end-to-end output NMSE when only that layer is
quantized). Assuming independent noise sources add in power at the output,

    minimize  Σ_l e[l, o_l]   subject to   Σ_l n_l · b_{o_l} <= budget_bits

which is a multiple-choice knapsack problem. :func:`solve_dp` solves it exactly when
the GCD-reduced state space fits (and conservatively otherwise), :func:`solve_greedy`
is the classic sensitivity-per-bit heuristic, and :func:`pareto_frontier` extracts the
optimal error for *every* budget from a single DP table.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from functools import reduce
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .metrics import nmse_to_sqnr
from .profiler import OutputMetrics, Profiler, ProfileResult, QuantConfig, parse_config
from .quantizers import QuantSpec

DEFAULT_OPTIONS = ("W4A8", "W8A8", "FP16")


class InfeasibleBudgetError(ValueError):
    """The budget is smaller than the cheapest possible assignment."""


@dataclass
class SolverProblem:
    """A mixed-precision assignment problem (pure numbers, no model needed)."""

    layers: list[str]
    params: list[int]
    options: list[str]
    bits: list[int]
    error: np.ndarray

    def __post_init__(self) -> None:
        self.error = np.asarray(self.error, dtype=np.float64)
        n_layers, n_options = len(self.layers), len(self.options)
        if n_layers == 0 or n_options == 0:
            raise ValueError("need at least one layer and one option")
        if len(self.params) != n_layers or len(self.bits) != n_options:
            raise ValueError("params/bits length mismatch")
        if self.error.shape != (n_layers, n_options):
            raise ValueError(f"error must have shape {(n_layers, n_options)}")
        if np.any(~np.isfinite(self.error)) or np.any(self.error < 0):
            raise ValueError("errors must be finite and non-negative")
        if any(p <= 0 for p in self.params) or any(b <= 0 for b in self.bits):
            raise ValueError("params and bits must be positive")

    @classmethod
    def from_profile(
        cls, profile: ProfileResult, options: Sequence[str] = DEFAULT_OPTIONS
    ) -> SolverProblem:
        """Build a problem from isolation NMSE measured by :meth:`Profiler.profile`."""
        missing = [o for o in options if o not in profile.isolation]
        if missing:
            raise KeyError(f"options {missing} have no isolation data; profiled {profile.labels}")
        layers = profile.layer_names
        error = np.array(
            [[max(0.0, profile.isolation[o][name].nmse) for o in options] for name in layers]
        )
        return cls(
            layers=layers,
            params=[layer.n_params for layer in profile.layers],
            options=list(options),
            bits=[profile.config(o).weight.bits for o in options],
            error=error,
        )

    @property
    def total_params(self) -> int:
        return int(sum(self.params))

    @property
    def fp32_bits(self) -> int:
        return 32 * self.total_params

    def cost_matrix(self) -> np.ndarray:
        return np.outer(np.asarray(self.params, dtype=np.int64), np.asarray(self.bits, np.int64))

    def budget_for_ratio(self, ratio: float) -> float:
        """Bit budget for a compression ratio vs. FP32 weights."""
        if ratio <= 0:
            raise ValueError("ratio must be positive")
        return self.fp32_bits / ratio

    def budget_for_avg_bits(self, avg_bits: float) -> float:
        return avg_bits * self.total_params

    def evaluate(self, choice: Sequence[int], method: str = "manual") -> Assignment:
        """Wrap option indices (one per layer) as an :class:`Assignment`."""
        idx = list(choice)
        costs = self.cost_matrix()
        total = int(sum(costs[i, o] for i, o in enumerate(idx)))
        err = float(sum(self.error[i, o] for i, o in enumerate(idx)))
        return Assignment(
            choice={name: self.options[o] for name, o in zip(self.layers, idx, strict=True)},
            indices=idx,
            total_bits=total,
            predicted_nmse=err,
            total_params=self.total_params,
            method=method,
        )


@dataclass
class Assignment:
    """One bitwidth choice per layer with its predicted cost and error."""

    choice: dict[str, str]
    indices: list[int]
    total_bits: int
    predicted_nmse: float
    total_params: int
    method: str = "dp"
    exact: bool = True

    @property
    def avg_bits(self) -> float:
        return self.total_bits / self.total_params

    @property
    def compression_ratio(self) -> float:
        return 32.0 * self.total_params / self.total_bits

    @property
    def size_mb(self) -> float:
        return self.total_bits / 8 / 1e6

    @property
    def predicted_sqnr(self) -> float:
        return nmse_to_sqnr(self.predicted_nmse)

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for opt in self.choice.values():
            out[opt] = out.get(opt, 0) + 1
        return out


# --------------------------------------------------------------------------- DP


@dataclass
class _Table:
    dp: np.ndarray
    choice: np.ndarray
    costs: np.ndarray
    unit: float
    exact: bool


def _build_table(problem: SolverProblem, budget_bits: float, max_states: int) -> _Table:
    costs = problem.cost_matrix()
    g = reduce(math.gcd, costs.ravel().tolist())
    if budget_bits / g <= max_states:
        unit: float = float(g)
        costs_u = costs // g
        n_states = math.floor(budget_bits / g + 1e-9)
        exact = True
    else:
        # Round costs *up* onto a coarser grid: every solution stays feasible.
        unit = budget_bits / max_states
        costs_u = np.ceil(costs / unit - 1e-9).astype(np.int64)
        n_states = max_states
        exact = False
    if int(costs_u.min(axis=1).sum()) > n_states:
        raise InfeasibleBudgetError(
            f"budget of {budget_bits:.0f} bits is below the cheapest assignment "
            f"({int(costs.min(axis=1).sum())} bits)"
        )
    n_layers, n_options = costs_u.shape
    dp = np.full(n_states + 1, np.inf)
    dp[0] = 0.0
    choice = np.zeros((n_layers, n_states + 1), dtype=np.int16)
    for i in range(n_layers):
        new = np.full_like(dp, np.inf)
        for o in range(n_options):
            c = int(costs_u[i, o])
            if c > n_states:
                continue
            cand = np.full_like(dp, np.inf)
            cand[c:] = dp[: n_states + 1 - c] + problem.error[i, o]
            better = cand < new
            new[better] = cand[better]
            choice[i, better] = o
        dp = new
    return _Table(dp=dp, choice=choice, costs=costs_u, unit=unit, exact=exact)


def _backtrack(table: _Table, state: int) -> list[int]:
    n_layers = table.choice.shape[0]
    picks = [0] * n_layers
    b = state
    for i in range(n_layers - 1, -1, -1):
        o = int(table.choice[i, b])
        picks[i] = o
        b -= int(table.costs[i, o])
    if b != 0:
        raise RuntimeError("DP backtracking failed")
    return picks


def solve_dp(problem: SolverProblem, budget_bits: float, max_states: int = 250_000) -> Assignment:
    """Minimum predicted error subject to the bit budget (exact multiple-choice knapsack)."""
    table = _build_table(problem, budget_bits, max_states)
    state = int(np.argmin(table.dp))
    assignment = problem.evaluate(_backtrack(table, state), method="dp")
    assignment.exact = table.exact
    return assignment


def pareto_frontier(
    problem: SolverProblem, n_points: int = 40, max_states: int = 250_000
) -> list[Assignment]:
    """Error-optimal assignments across all budgets, from cheapest to most precise.

    Uses one DP table over the full budget range; a point is kept only if it strictly
    improves the error of every cheaper point. At most ``n_points`` evenly spaced (in
    cost) points are returned, always including both ends.
    """
    max_budget = float(problem.cost_matrix().max(axis=1).sum())
    table = _build_table(problem, max_budget, max_states)
    states = []
    best = np.inf
    for b in np.flatnonzero(np.isfinite(table.dp)):
        if table.dp[b] < best * (1 - 1e-12):
            best = float(table.dp[b])
            states.append(int(b))
    if len(states) > n_points:
        picks = np.unique(np.linspace(0, len(states) - 1, n_points).round().astype(int))
        states = [states[i] for i in picks]
    frontier = []
    for s in states:
        a = problem.evaluate(_backtrack(table, s), method="dp")
        a.exact = table.exact
        frontier.append(a)
    return frontier


def solve_greedy(problem: SolverProblem, budget_bits: float) -> Assignment:
    """Start at the highest precision; repeatedly take the cheapest error-per-bit downgrade."""
    costs = problem.cost_matrix()
    n_layers = len(problem.layers)
    # within each layer start from the most precise option with the lowest error
    current = [int(np.lexsort((problem.error[i], -costs[i]))[0]) for i in range(n_layers)]
    total = int(sum(costs[i, o] for i, o in enumerate(current)))
    while total > budget_bits:
        best: tuple[float, int, int] | None = None
        for i, o in enumerate(current):
            for cand in range(len(problem.options)):
                saved = costs[i, o] - costs[i, cand]
                if saved <= 0:
                    continue
                rate = (problem.error[i, cand] - problem.error[i, o]) / saved
                if best is None or rate < best[0]:
                    best = (float(rate), i, cand)
        if best is None:
            raise InfeasibleBudgetError("budget is below the cheapest assignment")
        _, i, cand = best
        total -= int(costs[i, current[i]] - costs[i, cand])
        current[i] = cand
    return problem.evaluate(current, method="greedy")


def solve_brute_force(problem: SolverProblem, budget_bits: float) -> Assignment:
    """Exhaustive search (for testing; exponential in the number of layers)."""
    costs = problem.cost_matrix()
    best: tuple[float, list[int]] | None = None
    for combo in itertools.product(range(len(problem.options)), repeat=len(problem.layers)):
        cost = sum(costs[i, o] for i, o in enumerate(combo))
        if cost > budget_bits:
            continue
        err = float(sum(problem.error[i, o] for i, o in enumerate(combo)))
        if best is None or err < best[0]:
            best = (err, list(combo))
    if best is None:
        raise InfeasibleBudgetError("no feasible assignment")
    return problem.evaluate(best[1], method="brute_force")


def uniform_assignment(problem: SolverProblem, option: str) -> Assignment:
    o = problem.options.index(option)
    return problem.evaluate([o] * len(problem.layers), method=f"uniform:{option}")


# --------------------------------------------------------------------------- policies


@dataclass
class LayerPolicy:
    """Deployable precision for one layer."""

    weight_bits: int
    act_bits: int
    granularity: str
    symmetric: bool = True
    weight_observer: str = "minmax"
    act_observer: str = "minmax"
    smooth_alpha: float | None = None
    float_format: str = "fp16"
    config: str = ""

    @classmethod
    def from_config(cls, cfg: QuantConfig) -> LayerPolicy:
        return cls(
            weight_bits=cfg.weight.bits,
            act_bits=cfg.act.bits,
            granularity=cfg.weight.granularity,
            symmetric=cfg.weight.symmetric,
            weight_observer=cfg.weight.observer,
            act_observer=cfg.act.observer,
            smooth_alpha=cfg.smooth_alpha,
            float_format=cfg.weight.float_format,
            config=cfg.label,
        )

    def to_config(self) -> QuantConfig:
        weight = QuantSpec.from_dict(
            {
                "bits": self.weight_bits,
                "granularity": self.granularity,
                "symmetric": self.symmetric,
                "observer": self.weight_observer,
                "float_format": self.float_format,
            }
        )
        act = QuantSpec.from_dict(
            {
                "bits": self.act_bits,
                "granularity": "per_tensor",
                "observer": self.act_observer,
                "float_format": self.float_format,
            }
        )
        return QuantConfig(weight=weight, act=act, smooth_alpha=self.smooth_alpha)


@dataclass
class MixedPrecisionPolicy:
    """A per-layer precision policy that can be saved, loaded and simulated."""

    layers: dict[str, LayerPolicy]
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_assignment(
        cls,
        assignment: Assignment,
        configs: Mapping[str, QuantConfig] | ProfileResult,
        metadata: Mapping[str, Any] | None = None,
    ) -> MixedPrecisionPolicy:
        lookup = (
            {c.label: c for c in configs.configs}
            if isinstance(configs, ProfileResult)
            else dict(configs)
        )
        layers = {
            name: LayerPolicy.from_config(lookup[opt]) for name, opt in assignment.choice.items()
        }
        meta = {
            "avg_weight_bits": round(assignment.avg_bits, 4),
            "compression_ratio_vs_fp32": round(assignment.compression_ratio, 4),
            "weight_size_mb": round(assignment.size_mb, 6),
            "predicted_output_sqnr_db": round(assignment.predicted_sqnr, 3),
            "solver": assignment.method,
            "exact": assignment.exact,
            "option_counts": assignment.counts(),
        }
        meta.update(metadata or {})
        return cls(layers=layers, metadata=meta)

    @classmethod
    def uniform(cls, layer_names: Sequence[str], config: QuantConfig) -> MixedPrecisionPolicy:
        return cls(layers={n: LayerPolicy.from_config(config) for n in layer_names})

    def to_configs(self) -> dict[str, QuantConfig]:
        return {name: lp.to_config() for name, lp in self.layers.items()}

    def to_dict(self) -> dict[str, Any]:
        return {
            "quantscope_policy": 1,
            "metadata": self.metadata,
            "layers": {name: asdict(lp) for name, lp in self.layers.items()},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MixedPrecisionPolicy:
        if "layers" not in data:
            raise ValueError("not a quantscope policy: missing 'layers'")
        layers = {name: LayerPolicy(**dict(lp)) for name, lp in data["layers"].items()}
        return cls(layers=layers, metadata=dict(data.get("metadata", {})))

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix.lower() in (".yaml", ".yml"):
            p.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False))
        else:
            p.write_text(json.dumps(self.to_dict(), indent=2))
        return p

    @classmethod
    def load(cls, path: str | Path) -> MixedPrecisionPolicy:
        p = Path(path)
        text = p.read_text()
        if p.suffix.lower() in (".yaml", ".yml"):
            return cls.from_dict(yaml.safe_load(text))
        return cls.from_dict(json.loads(text))

    def avg_bits(self, params: Mapping[str, int]) -> float:
        total = sum(params[n] for n in self.layers)
        return sum(params[n] * lp.weight_bits for n, lp in self.layers.items()) / total


def verify_policy(
    profiler: Profiler,
    policy: MixedPrecisionPolicy,
    baselines: Sequence[str] = ("W8A8", "W4A8"),
) -> dict[str, OutputMetrics]:
    """Simulate the policy end-to-end next to uniform baselines."""
    results = {"policy": profiler.evaluate(policy.to_configs())}
    for label in baselines:
        results[f"uniform {label}"] = profiler.evaluate(profiler.uniform(parse_config(label)))
    return results
