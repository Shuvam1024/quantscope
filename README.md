# quantscope

[![CI](https://github.com/Shuvam1024/quantscope/actions/workflows/ci.yml/badge.svg)](https://github.com/Shuvam1024/quantscope/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-4f46e5)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20%7C%20CUDA-e11d48)
[![License: MIT](https://img.shields.io/badge/license-MIT-0d9488)](LICENSE)

**A post-training quantization microscope for PyTorch.** quantscope tells you *which*
layers break when you quantize a model to INT8/INT4, *why* they break (activation outlier
channels, wasted weight range, error that compounds downstream), and *what the cheapest
fix is*: the exact set of layers to keep in higher precision, or to smooth, for a given
memory budget, solved optimally and then verified end-to-end.

```bash
pip install "quantscope @ git+https://github.com/Shuvam1024/quantscope"
quantscope demo          # ~20 s on a laptop CPU: profile -> solve -> verify -> plots + HTML report
```

![Pareto frontier](docs/assets/pareto_frontier.png)

On the built-in outlier Transformer, uniform W8A8 keeps only **9.6 dB** output SQNR (85%
top-1 agreement with FP32) because a handful of LayerNorm-fed activation channels are
60x larger than the rest. At the **same 4x compression**, the quantscope policy reaches
**31.5 dB and 100% agreement**. At **5x** it gets **20.6 dB / 98.8%**, while uniform W6A8
gets 9.2 dB / 85.2% at 5.33x. The solver's prediction (dotted lines) is within ~1.5 dB of
the measured result across the whole frontier.

---

## What it does

| Stage | What you get |
|---|---|
| **Fake-quantization engine** | INT2-INT8, FP16/BF16 passthrough; per-tensor / per-channel; symmetric / affine; MinMax, percentile and MSE-optimal observers; SmoothQuant migration with any `α` |
| **Layer microscope** | auto-discovers `Linear` / `Conv1d` / `Conv2d`, flags layers fed directly by a norm layer, and computes SQNR, cosine, NMSE, KL, activation kurtosis, outlier ratios (max/p99 and max/median channel) and weight range utilization |
| **Three sensitivity views** | *local* (the layer's own output), *isolation* (only this layer quantized, error at the model output) and *cumulative* (layers 1..i quantized: where error compounds) |
| **Mixed-precision solver** | exact multiple-choice knapsack DP (GCD-reduced, provably optimal; brute-force-checked in tests), greedy sensitivity-per-bit baseline, full Pareto frontier from one DP table |
| **Deployable policy** | JSON/YAML `{layer: {weight_bits, act_bits, granularity, smooth_alpha, ...}}`, re-simulated end-to-end against uniform INT8/INT4 |
| **Reports** | publication-quality figures and a single-file interactive HTML report (sortable layer table, embedded plots, policy download) |
| **ONNX** | export, plus weight-only fragility inspection of *any* `.onnx` file |

## Where does the error come from?

![Layer sensitivity heatmap](docs/assets/layer_sensitivity_heatmap.png)

Each cell is the model-output SQNR when **only that layer** is quantized. The ◆ layers take
their input straight from a LayerNorm, and they are exactly the ones that collapse under
per-tensor INT8 activations (`blocks.0.qkv`: 11 dB). SmoothQuant (`+SQ0.5`) lifts them to
42-46 dB. Per-tensor INT4 weights (`W4A8-pt`) are much worse than per-channel almost
everywhere, and the classifier `head` is the most fragile layer at INT4.

## Why does it break?

![Outlier spectrum](docs/assets/outlier_kurtosis_spectrum.png)

Left: the channel outlier ratio (largest channel max / median channel max) and kurtosis
of every layer's input. Middle: the larger the outlier ratio, the worse the INT8
activation SQNR, and the arrows show how far SmoothQuant moves each layer. Right: the `α`
sweep for the whole model.

![Error propagation](docs/assets/error_propagation.png)

The cumulative curve shows that, at W8A8, almost all of the end-to-end error is already
there after the first layer, so one layer is the whole problem.

## Results

Reproduce everything with `python benchmarks/reproduce.py` (about one minute on CPU). Full
tables, including greedy-vs-DP and the fraction of weights kept at 8 bits or more, are in
[benchmarks/RESULTS.md](benchmarks/RESULTS.md).

Model-output SQNR in dB (top-1 agreement with FP32 in parentheses):

| model | uniform W8A8 (4x) | QuantScope 4x | uniform W6A8 (5.33x) | QuantScope 5x | uniform W4A8 (8x) | QuantScope 7x |
|---|---:|---:|---:|---:|---:|---:|
| Outlier Transformer (17 layers, 0.79M weights) | 9.6 (85.2%) | **31.5** (100%) | 9.2 (85.2%) | **20.6** (98.8%) | 2.7 (67.6%) | **13.1** (93.4%) |
| MiniResNet (10 layers, 0.31M weights) | 37.0 (99.2%) | **40.4** (98.4%) | 30.0 (100%) | **35.4** (99.2%) | 17.4 (100%) | **25.7** (100%) |
| Edge MLP (4 layers, 28K weights) | 23.0 (97.0%) | **29.6** (98.8%) | 22.4 (96.6%) | **26.9** (97.9%) | 16.8 (93.6%) | **20.5** (95.1%) |

QuantScope columns use the solver with options {W4A8, W4A8+SQ0.5, W6A8, W8A8, W8A8+SQ0.5,
FP16}. Without the SmoothQuant options, the Transformer still gets 19.3 dB at 4x (vs. 9.6 for
uniform INT8), mostly by keeping 3 of its 17 layers in FP16: the two worst outlier
projections (`blocks.0.qkv`, `blocks.0.fc1`) and the classifier head. The models are seeded and
synthetic so every number is reproducible offline. Fidelity is measured against the FP32
model itself, which is the standard label-free PTQ evaluation (see
[ARCHITECTURE.md](docs/ARCHITECTURE.md#7-built-in-benchmark-models)).

## Command line

```bash
# 1. Per-layer diagnostics (built-in model, or your own factory: pkg.module:fn / file.py:fn)
quantscope profile --model transformer --configs W8A8,FP16,W8A8+SQ0.5,W4A8 --out profile.json

# 2. Optimal mixed precision for a budget (compression ratio or average bits)
quantscope solve --profile profile.json --options W4A8,W8A8,W8A8+SQ0.5,FP16 \
                 --target-ratio 5 --out policy.yaml --frontier frontier.json

# 3. Verify end-to-end against uniform baselines
quantscope compare --model transformer --policy policy.yaml --baselines W8A8,W4A8

# 4. Interactive HTML report
quantscope report --profile profile.json --policy policy.yaml --out report.html

# ONNX: export, then rank any model's weight tensors by quantization fragility
quantscope onnx-export --model resnet --out resnet.onnx
quantscope onnx-inspect resnet.onnx --bits 8,4,3
```

Config labels: `W{w}A{a}` (per-channel weights, per-tensor activations), `-pt` for per-tensor
weights, `+SQ{α}` for SmoothQuant, plus `FP16`, `BF16` and `FP32`.

## Python API

```python
from quantscope.profiler import Profiler, parse_config
from quantscope.solver import MixedPrecisionPolicy, SolverProblem, solve_dp, verify_policy

profiler = Profiler(model, calib_inputs, eval_inputs)  # any nn.Module
profile = profiler.profile([parse_config(c) for c in ("W4A8", "W8A8", "FP16")])
print(profile.most_sensitive("W4A8", k=5))

problem = SolverProblem.from_profile(profile, ["W4A8", "W8A8", "FP16"])
assignment = solve_dp(problem, problem.budget_for_ratio(5.0))
policy = MixedPrecisionPolicy.from_assignment(assignment, profile)
policy.save("policy.yaml")
print(verify_policy(profiler, policy))  # measured, not predicted
```

`Profiler.quantized(assignment)` is a context manager that fake-quantizes weights in place
and installs activation hooks only inside the `with` block, so you can run your own task
metric under any what-if configuration without copying the model. See
[examples/custom_model.py](examples/custom_model.py).

## Repository layout

| Path | What's there |
|---|---|
| [`src/quantscope/`](src/quantscope) | The library and CLI: `quantizers.py`, `metrics.py`, `profiler.py`, `solver.py`, `models.py`, `benchmarks.py`, `viz.py`, `report.py`, `onnx_tools.py` |
| [`benchmarks/`](benchmarks) | [`reproduce.py`](benchmarks/reproduce.py) reruns every experiment; [`RESULTS.md`](benchmarks/RESULTS.md) and [`results/`](benchmarks/results) hold the committed tables, 5x policies and a sample HTML report |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Numerical model, solver formulation, package layout and known limits |
| [`docs/assets/`](docs/assets) | Figures for the outlier Transformer (top level), plus [`resnet/`](docs/assets/resnet) and [`mlp/`](docs/assets/mlp) |
| [`examples/custom_model.py`](examples/custom_model.py) | Profiling and solving mixed precision for your own `nn.Module` |
| [`tests/`](tests) | Quantizer, metric, profiler, solver, report and CLI tests |

## How it works

1. **Calibrate once.** Forward pre-hooks record each layer's input sample, per-channel
   activation maxima, execution order, and whether the input tensor *is* a normalization
   layer's output.
2. **Simulate anything.** Each layer gets its weights fake-quantized (optionally after
   SmoothQuant scaling `W·diag(s)`) and a pre-hook that applies `X·diag(s)⁻¹` and
   activation fake-quantization with qparams calibrated on the recorded sample.
   Everything is restored on exit, even on exceptions.
3. **Measure sensitivity** locally, in isolation and cumulatively.
4. **Solve.** With isolation NMSE `e[l,o]` and costs `n_l·b_o`, minimize `Σ e` subject to
   `Σ n_l·b_o ≤ B`, a multiple-choice knapsack problem solved exactly by DP. Under the
   additive-noise assumption this is the optimal output-noise allocation, and the
   frontier plot shows how well that assumption holds.
5. **Verify** the chosen policy by simulating it end-to-end.

The full design, including the numerical model, module boundaries and known limits, is in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,onnx]"
ruff check . && ruff format --check . && mypy src && pytest --cov=quantscope
```

The test suite (180+ tests, ~98% line coverage) checks quantizer invariants (half-step
error bound, exact zero, idempotence, ~6 dB/bit), metric identities, SmoothQuant's
floating-point equivalence, simulator restore-on-exit, DP optimality against brute force,
the plots and report, and every CLI command. CI runs lint, type-check, tests on Python
3.11/3.12 and an end-to-end demo, using CPU-only PyTorch.

## Limitations

* Simulated (fake) quantization measures numerical fidelity, not latency. Pair the policy
  with your deployment toolchain (TensorRT, ONNX Runtime, ExecuTorch, TFLite).
* Activations are quantized at layer inputs, per-tensor by default. Compression counts
  quantizable weights only.
* The solver assumes per-layer noise adds at the output. The verify step exists to catch
  the cases where it does not.

## License

MIT © 2026 Shuvam Mukherjee
