import itertools
import math

import numpy as np
import pytest

from quantscope.profiler import Profiler, ProfileResult, make_config, parse_config
from quantscope.solver import (
    Assignment,
    InfeasibleBudgetError,
    LayerPolicy,
    MixedPrecisionPolicy,
    SolverProblem,
    pareto_frontier,
    solve_brute_force,
    solve_dp,
    solve_greedy,
    uniform_assignment,
    verify_policy,
)


def random_problem(seed: int, n_layers: int = 6) -> SolverProblem:
    rng = np.random.default_rng(seed)
    params = rng.integers(10, 400, n_layers).tolist()
    bits = [4, 8, 16]
    base = rng.lognormal(-4, 1.5, n_layers)
    # error drops ~16x per doubling of bits, with per-layer sensitivity
    error = np.stack([base, base / 16 * rng.uniform(0.5, 2), base / 4096], axis=1)
    return SolverProblem(
        layers=[f"l{i}" for i in range(n_layers)],
        params=params,
        options=["W4A8", "W8A8", "FP16"],
        bits=bits,
        error=error,
    )


def test_problem_validation() -> None:
    with pytest.raises(ValueError):
        SolverProblem([], [], ["a"], [4], np.zeros((0, 1)))
    with pytest.raises(ValueError):
        SolverProblem(["a"], [10], ["x", "y"], [4, 8], np.zeros((1, 3)))
    with pytest.raises(ValueError):
        SolverProblem(["a"], [10], ["x"], [4], np.array([[-1.0]]))
    with pytest.raises(ValueError):
        SolverProblem(["a"], [10], ["x"], [4], np.array([[np.nan]]))
    with pytest.raises(ValueError):
        SolverProblem(["a"], [0], ["x"], [4], np.array([[0.1]]))
    with pytest.raises(ValueError):
        SolverProblem(["a", "b"], [1], ["x"], [4], np.zeros((2, 1)))


def test_budget_helpers() -> None:
    p = random_problem(0)
    assert p.budget_for_ratio(4.0) == pytest.approx(8 * p.total_params)
    assert p.budget_for_avg_bits(6.0) == pytest.approx(6 * p.total_params)
    with pytest.raises(ValueError):
        p.budget_for_ratio(0)


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("avg_bits", [4.5, 6.0, 9.0, 12.0])
def test_dp_matches_brute_force(seed: int, avg_bits: float) -> None:
    p = random_problem(seed)
    budget = p.budget_for_avg_bits(avg_bits)
    dp = solve_dp(p, budget)
    bf = solve_brute_force(p, budget)
    assert dp.exact
    assert dp.total_bits <= budget
    assert dp.predicted_nmse == pytest.approx(bf.predicted_nmse, rel=1e-9)


@pytest.mark.parametrize("seed", range(5))
def test_greedy_is_feasible_and_never_beats_dp(seed: int) -> None:
    p = random_problem(seed, n_layers=12)
    for avg_bits in (5.0, 7.0, 10.0):
        budget = p.budget_for_avg_bits(avg_bits)
        g = solve_greedy(p, budget)
        d = solve_dp(p, budget)
        assert g.total_bits <= budget
        assert d.predicted_nmse <= g.predicted_nmse + 1e-15


def test_coarse_grid_stays_feasible_and_near_optimal() -> None:
    p = random_problem(3, n_layers=10)
    budget = p.budget_for_avg_bits(7.0)
    exact = solve_dp(p, budget)
    coarse = solve_dp(p, budget, max_states=200)
    assert not coarse.exact
    assert coarse.total_bits <= budget
    assert coarse.predicted_nmse >= exact.predicted_nmse - 1e-15
    assert coarse.predicted_nmse <= exact.predicted_nmse * 3


def test_generous_budget_selects_most_precise() -> None:
    p = random_problem(1)
    a = solve_dp(p, p.budget_for_avg_bits(16))
    assert set(a.choice.values()) == {"FP16"}
    assert a.compression_ratio == pytest.approx(2.0)


def test_tight_budget_selects_cheapest() -> None:
    p = random_problem(1)
    a = solve_dp(p, p.budget_for_avg_bits(4))
    assert set(a.choice.values()) == {"W4A8"}
    assert a.avg_bits == pytest.approx(4.0)


def test_infeasible_budget_raises() -> None:
    p = random_problem(2)
    for solver in (solve_dp, solve_greedy, solve_brute_force):
        with pytest.raises(InfeasibleBudgetError):
            solver(p, p.budget_for_avg_bits(3.0))


def test_sensitive_layer_is_protected() -> None:
    error = np.array([[1e-2, 1e-4], [1e-5, 1e-7], [1e-5, 1e-7], [1e-5, 1e-7]])
    p = SolverProblem(["a", "b", "c", "d"], [100] * 4, ["W4A8", "W8A8"], [4, 8], error)
    a = solve_dp(p, p.budget_for_avg_bits(5.0))
    assert a.choice == {"a": "W8A8", "b": "W4A8", "c": "W4A8", "d": "W4A8"}


def test_same_bit_options_pick_lower_error() -> None:
    error = np.array([[0.5, 0.1], [0.2, 0.3]])
    p = SolverProblem(["a", "b"], [10, 10], ["W8A8", "W8A8+SQ0.5"], [8, 8], error)
    a = solve_dp(p, p.budget_for_avg_bits(8))
    assert a.choice == {"a": "W8A8+SQ0.5", "b": "W8A8"}
    assert a.predicted_nmse == pytest.approx(0.3)


def test_assignment_properties() -> None:
    a = Assignment({"x": "W4A8"}, [0], total_bits=400, predicted_nmse=0.01, total_params=100)
    assert a.avg_bits == 4.0
    assert a.compression_ratio == 8.0
    assert a.size_mb == pytest.approx(50 / 1e6)
    assert a.predicted_sqnr == pytest.approx(20.0)
    assert a.counts() == {"W4A8": 1}


def test_pareto_frontier_is_monotone_and_optimal() -> None:
    p = random_problem(4, n_layers=7)
    frontier = pareto_frontier(p, n_points=1000)
    bits = [a.total_bits for a in frontier]
    errs = [a.predicted_nmse for a in frontier]
    assert bits == sorted(bits)
    assert all(e1 > e2 for e1, e2 in itertools.pairwise(errs))
    assert frontier[0].total_bits == int(p.cost_matrix().min(axis=1).sum())
    for a in frontier:
        assert a.predicted_nmse == pytest.approx(solve_dp(p, a.total_bits).predicted_nmse)


def test_pareto_frontier_subsampling() -> None:
    p = random_problem(5, n_layers=10)
    full = pareto_frontier(p, n_points=10_000)
    few = pareto_frontier(p, n_points=5)
    assert len(few) == 5 <= len(full)
    assert few[0].total_bits == full[0].total_bits
    assert few[-1].total_bits == full[-1].total_bits


def test_uniform_assignment() -> None:
    p = random_problem(0)
    a = uniform_assignment(p, "W8A8")
    assert a.avg_bits == 8.0
    assert a.predicted_nmse == pytest.approx(float(p.error[:, 1].sum()))


# --------------------------------------------------------------------------- with a profile


def test_problem_from_profile(transformer_profile: ProfileResult) -> None:
    p = SolverProblem.from_profile(transformer_profile)
    assert p.layers == transformer_profile.layer_names
    assert p.bits == [4, 8, 16]
    head = p.layers.index("head")
    assert p.error[head, 0] > p.error[head, 2]
    with pytest.raises(KeyError):
        SolverProblem.from_profile(transformer_profile, options=["W2A8"])


def test_policy_roundtrip(transformer_profile: ProfileResult, tmp_path) -> None:  # type: ignore[no-untyped-def]
    p = SolverProblem.from_profile(transformer_profile)
    a = solve_dp(p, p.budget_for_ratio(5.0))
    policy = MixedPrecisionPolicy.from_assignment(a, transformer_profile, {"model": "t"})
    assert policy.metadata["model"] == "t"
    assert policy.metadata["compression_ratio_vs_fp32"] >= 5.0
    for suffix in (".json", ".yaml"):
        loaded = MixedPrecisionPolicy.load(policy.save(tmp_path / f"policy{suffix}"))
        assert loaded.layers == policy.layers
        assert loaded.metadata["solver"] == "dp"
    params = dict(zip(p.layers, p.params, strict=True))
    assert policy.avg_bits(params) == pytest.approx(a.avg_bits)
    with pytest.raises(ValueError):
        MixedPrecisionPolicy.from_dict({"metadata": {}})


def test_layer_policy_config_roundtrip() -> None:
    for text in ("W4A8", "W8A8-pt", "W8A8+SQ0.5", "FP16", "BF16"):
        cfg = parse_config(text)
        assert LayerPolicy.from_config(cfg).to_config() == cfg
    assert LayerPolicy.from_config(make_config(4)).config == "W4A8"


def test_solved_policy_beats_uniform_int4_end_to_end(
    transformer_profiler: Profiler, transformer_profile: ProfileResult
) -> None:
    p = SolverProblem.from_profile(transformer_profile)
    a = solve_dp(p, p.budget_for_ratio(5.0))
    policy = MixedPrecisionPolicy.from_assignment(a, transformer_profile)
    results = verify_policy(transformer_profiler, policy)
    assert set(results) == {"policy", "uniform W8A8", "uniform W4A8"}
    assert results["policy"].sqnr > results["uniform W4A8"].sqnr + 3
    assert math.isfinite(results["policy"].kl)


def test_uniform_policy_matches_uniform_simulation(transformer_profiler: Profiler) -> None:
    cfg = make_config(8)
    policy = MixedPrecisionPolicy.uniform(transformer_profiler.layer_names, cfg)
    a = transformer_profiler.evaluate(policy.to_configs())
    b = transformer_profiler.evaluate(transformer_profiler.uniform(cfg))
    assert a.sqnr == pytest.approx(b.sqnr)
