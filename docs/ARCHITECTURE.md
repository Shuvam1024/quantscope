# quantscope architecture

This document is the design contract for quantscope. It describes the problem, the
numerical model, the module boundaries and the data that flows between them.

## 1. Problem

Post-training quantization (PTQ) maps FP32 weights and activations to low-bit integers
without retraining. Uniform INT8 usually works; uniform INT4 often does not. When it
fails, the failure is rarely uniform across the network: a handful of layers (often the
first/last layers, or projections fed by LayerNorm outputs that carry outlier channels)
account for most of the output error.

Engineers shipping models to edge devices need three answers:

1. **Where** does the error come from? (per-layer sensitivity)
2. **Why** is that layer sensitive? (activation outliers, wasted weight range,
   error amplification downstream)
3. **What** is the cheapest fix? (the minimal set of layers to keep at higher
   precision for a memory budget, or whether outlier smoothing is enough)

quantscope answers all three with simulated (fake) quantization, so it runs on any
`nn.Module` on CPU, without vendor toolchains.

## 2. Numerical model

### 2.1 Uniform affine quantization

For a tensor `x`, bitwidth `b`, scale `s` and zero-point `z`:

```
q   = clamp(round(x / s) + z, q_min, q_max)
x̂   = (q - z) · s
```

* **Symmetric**: `z = 0`, restricted range `[-(2^(b-1) - 1), 2^(b-1) - 1]`,
  `s = max|x| / q_max`. (INT2 symmetric is therefore ternary.)
* **Asymmetric (affine)**: `[0, 2^b - 1]`, `s = (hi - lo) / (2^b - 1)`,
  `z = round(-lo / s)`, with `lo ≤ 0 ≤ hi` so that zero is exactly representable.
* **Granularity**: per-tensor (one `s`) or per-channel (one `s` per output channel
  for weights, axis 0 for `Linear`/`Conv1d`/`Conv2d`).
* **Float formats**: `bits=16` is an FP16 or BF16 round-trip cast; `bits=32` is the
  identity. These let the solver treat "keep this layer in half precision" as just
  another candidate.

### 2.2 Calibration observers

An observer turns calibration data into a clipping range `[lo, hi]`:

| Observer     | Range                                                   | Use                      |
|--------------|---------------------------------------------------------|--------------------------|
| `minmax`     | exact min / max                                         | weights, benign acts     |
| `percentile` | p-th percentile of `|x|` (or both tails, asymmetric)    | heavy-tailed activations |
| `mse`        | grid search over clip ratios minimizing `‖x − x̂‖²`      | low-bit weights          |

Observers are vectorized over channels for per-channel granularity.

### 2.3 SmoothQuant simulation

For a linear map `Y = X W^T`, SmoothQuant rescales input channel `j` by

```
s_j = max|X_j|^α / max|W_:,j|^(1-α)
X' = X · diag(s)^-1,  W' = W · diag(s)
```

which is an exact identity in floating point but moves the dynamic range of outlier
activation channels into the weights. quantscope applies `s` inside the simulator
(the activation is divided in a forward pre-hook, the weight is multiplied before
fake-quantization), so the reported gain is measured, not estimated. An `α` sweep
shows how much smoothing rescues each layer.

### 2.4 Metrics

For a reference `y` and a quantized output `ŷ`:

* **SQNR (dB)** = `10 log10(‖y‖² / ‖y − ŷ‖²)`
* **NMSE** = `‖y − ŷ‖² / ‖y‖²` (so SQNR = `−10 log10 NMSE`)
* **Cosine similarity** of the flattened tensors
* **KL divergence** between histograms of `y` and `ŷ` (layer outputs) or between
  softmax distributions (final logits)
* **Top-1 agreement** between FP32 and quantized predictions (label-free task proxy)
* **Activation kurtosis** (Pearson, normal = 3), **outlier ratio** `max|x| / p99|x|` and
  **channel ratio** `max_c(max|x_c|) / median_c(max|x_c|)`
* **Weight range utilization**: mean over output channels of `max|W_c| / max|W|`. A low
  value means per-tensor quantization wastes most of its levels on a few channels.

### 2.5 Sensitivity modes

* **Local**: quantize one layer and compare its output to FP32 on the recorded FP32
  input. Isolates the layer itself.
* **Isolation**: quantize only layer `i`, run the full model, compare final outputs.
  Captures downstream amplification. This is the solver's cost signal.
* **Cumulative**: quantize layers `1..i` in execution order. Shows where error
  compounds and where it is absorbed (e.g. by residual connections).

## 3. Mixed-precision solver

Each quantizable layer `l` has `n_l` weight parameters and a set of candidate
precision options `o` (for example W4A8, W8A8, FP16), each with weight bits `b_o` and a
measured isolation error `e_{l,o}` (output NMSE). Under the standard additive-noise
assumption (independent quantization noise sources add in power at the output):

```
minimize    Σ_l e_{l, o_l}
subject to  Σ_l n_l · b_{o_l} ≤ B
```

This is a multiple-choice knapsack problem.

* **Exact DP**: costs are divided by their GCD; if the state space fits, the DP is
  exact. Otherwise costs are rounded *up* onto a grid, which keeps every returned
  solution feasible (it can only be conservative). One DP pass yields the optimal
  error for every budget, so the whole Pareto frontier comes from a single table.
* **Greedy frontier**: start at the highest precision and repeatedly downgrade the
  layer with the smallest `Δerror / Δbits`. Fast, and a useful baseline for the DP.
* **Brute force** for small instances; used by the tests to prove DP optimality.

Budgets can be given as a compression ratio vs. FP32 (`B = 32 · Σ n_l / ratio`) or as an
average weight bitwidth. The chosen assignment is exported as a policy
(`{layer: {weight_bits, act_bits, granularity, ...}}`) in JSON or YAML, then
**verified end-to-end** by actually simulating it, next to uniform INT8 and INT4.
Predicted (additive) and measured errors are both reported, so the user can see when
the additive assumption breaks.

## 4. Package layout

```
src/quantscope/
  quantizers.py   QuantSpec, observers, qparams, fake_quantize, SmoothQuant factors
  metrics.py      SQNR / NMSE / cosine / KL / kurtosis / outlier ratios
  profiler.py     layer discovery, calibration hooks, quantization simulator,
                  local / isolation / cumulative sensitivity, ProfileResult (JSON)
  solver.py       SolverProblem, DP / greedy / brute force, Pareto frontier,
                  MixedPrecisionPolicy (JSON/YAML)
  models.py       MiniResNet, OutlierTransformer (pre-norm), EdgeMLP + synthetic data
  benchmarks.py   reproducible end-to-end experiments, uniform vs mixed precision
  viz.py          matplotlib figures (heatmap, outlier spectrum, Pareto frontier)
  report.py       self-contained HTML report
  onnx_tools.py   optional ONNX export and weight-only inspection
  cli.py          quantscope profile | solve | compare | report | demo | onnx-inspect
```

Dependency direction (no cycles):

```
quantizers ─┐
metrics ────┼─> profiler ─> solver ─> benchmarks ─> report ─> cli
models ─────┘                    └──> viz ──────────┘
```

## 5. Data flow

```
model + calibration batch
   │  Profiler.calibrate(): forward hooks record each layer's input sample,
   │  per-channel |x| max, execution order, and whether the input came
   │  straight from a normalization layer
   ▼
Profiler.profile(configs)  ── for each layer × config: local, isolation metrics
   │                       ── for the primary config: cumulative curve
   ▼
ProfileResult  (JSON-serializable, no tensors)
   │
   ├─> SolverProblem.from_profile(options) ─> solve_dp / greedy ─> policy.yaml
   │                                                   │
   │                       Profiler.evaluate(policy) <─┘  (measured end-to-end)
   ▼
viz.py figures + report.py HTML
```

## 6. Quantization simulator

`QuantSimulator.apply(assignment)` is a context manager. For every layer in the
assignment it:

1. saves the original weight,
2. computes the SmoothQuant factor (if requested) from the calibrated activation
   channel maxima,
3. fake-quantizes `W · diag(s)` in place,
4. registers a forward pre-hook that divides the input by `s` and fake-quantizes it
   with activation qparams calibrated on the (smoothed) recorded input sample,

and restores everything on exit, even if the body raises. The model is never
permanently modified, so hundreds of what-if configurations can be evaluated on the
same module without copying it.

Scope and limits (documented, not hidden):

* Activations are quantized at layer inputs (the tensors integer kernels consume).
  Weight compression counts quantizable weights only; biases and norms stay FP32.
* Grouped/depthwise convolutions are quantized but not smoothed.
* A module that is called more than once per forward (weight sharing) is profiled
  using its first call.

## 7. Built-in benchmark models

| Model                | Why it is interesting                                                    |
|----------------------|--------------------------------------------------------------------------|
| `MiniResNet`         | residual CNN, BN statistics warmed on data, first/last layer sensitivity |
| `OutlierTransformer` | pre-norm encoder with LLM-style outlier channels created by large        |
|                      | LayerNorm gains (compensated in the next projection so FP32 is unchanged) |
| `EdgeMLP`            | small control/regression net typical of embedded deployments             |

All models and data are seeded and synthetic, so every number in the README is
reproducible on a laptop CPU in seconds. The models are not trained for a task;
fidelity is measured against the FP32 model itself (SQNR, cosine, KL, top-1
agreement), which is the standard PTQ evaluation when labels are unavailable.

## 8. Quality bar

* `ruff check`, `ruff format --check`, `mypy` (no untyped defs) and `pytest` in CI on
  CPU-only PyTorch.
* Numerical tests check quantizer invariants (error bounds of `s/2`, exact zero,
  idempotence, monotone error in bitwidth), metric identities, SmoothQuant FP
  equivalence, simulator restore-on-exit, and DP optimality against brute force.
