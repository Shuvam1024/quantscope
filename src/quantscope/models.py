"""Self-contained benchmark architectures and seeded synthetic data.

The models are deliberately small (they profile in seconds on a laptop CPU) but
reproduce the structural properties that make real networks hard to quantize:

* :class:`OutlierTransformer` - a pre-norm Transformer encoder with heavy-tailed
  (Student-t) weights and LLM-style *outlier feature channels*: a few LayerNorm gains
  are scaled up by 10-60x, and the matching input columns of the next projection are
  scaled down by the same factor. The FP32 function is unchanged, but the
  activations feeding ``qkv`` and ``fc1`` now carry the same per-channel outliers that
  break per-tensor INT8 activation quantization in large language models.
* :class:`MiniResNet` - a residual CNN whose BatchNorm statistics are warmed on data.
* :class:`EdgeMLP` - a small control/regression network fed by unnormalized sensor
  channels with very different scales.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


def _student_t_(weight: torch.Tensor, gen: torch.Generator, df: float = 4.0) -> None:
    """Fill ``weight`` with heavy-tailed Student-t noise at variance 1/fan_in."""
    fan_in = weight[0].numel()
    normal = torch.randn(weight.shape, generator=gen)
    chi2 = torch.randn((*weight.shape, int(df)), generator=gen).pow(2).sum(-1)
    t = normal / torch.sqrt(chi2 / df)
    t = t / t.std()
    with torch.no_grad():
        weight.copy_(t / fan_in**0.5)


# --------------------------------------------------------------------------- Transformer


class TransformerBlock(nn.Module):
    """Pre-norm Transformer encoder block (attention + GELU MLP)."""

    def __init__(self, dim: int, heads: int, ff_dim: int) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.heads = heads
        self.ln1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, ff_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(ff_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        qkv = self.qkv(self.ln1(x)).reshape(b, t, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attn = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(attn.transpose(1, 2).reshape(b, t, d))
        return x + self.fc2(self.act(self.fc1(self.ln2(x))))


class OutlierTransformer(nn.Module):
    """Pre-norm Transformer encoder classifier with injectable outlier channels."""

    def __init__(
        self,
        vocab: int = 512,
        dim: int = 128,
        depth: int = 4,
        heads: int = 4,
        ff_dim: int = 512,
        seq_len: int = 32,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.embed = nn.Embedding(vocab, dim)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, dim))
        self.blocks = nn.ModuleList(TransformerBlock(dim, heads, ff_dim) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        self.outlier_channels: list[int] = []

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.embed(tokens) + self.pos[:, : tokens.shape[1]]
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x).mean(dim=1))

    def init_weights(self, gen: torch.Generator) -> None:
        with torch.no_grad():
            self.embed.weight.copy_(torch.randn(self.embed.weight.shape, generator=gen))
            self.pos.copy_(0.1 * torch.randn(self.pos.shape, generator=gen))
            for module in self.modules():
                if isinstance(module, nn.Linear):
                    _student_t_(module.weight, gen)
                    module.bias.copy_(0.02 * torch.randn(module.bias.shape, generator=gen))

    def inject_outliers(
        self, channels: list[int], gains: list[float], gen: torch.Generator | None = None
    ) -> None:
        """Scale LayerNorm gains on ``channels`` and compensate in the next projection.

        ``gains[i]`` is applied in block ``i`` (to both ``ln1`` -> ``qkv`` and ``ln2`` -> ``fc1``).
        The FP32 output is unchanged up to rounding.
        """
        if len(gains) != len(self.blocks):
            raise ValueError("need one gain per block")
        idx = torch.tensor(channels, dtype=torch.long)
        with torch.no_grad():
            for block, gain in zip(self.blocks, gains, strict=True):
                assert isinstance(block, TransformerBlock)
                for ln, lin in ((block.ln1, block.qkv), (block.ln2, block.fc1)):
                    jitter = 1.0
                    if gen is not None:
                        jitter = float(torch.empty(1).uniform_(0.7, 1.3, generator=gen))
                    g = gain * jitter
                    ln.weight[idx] *= g
                    ln.bias[idx] *= g
                    lin.weight[:, idx] /= g
        self.outlier_channels = list(channels)


# --------------------------------------------------------------------------- CNN


class BasicBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.shortcut: nn.Module = nn.Identity()
        if stride != 1 or cin != cout:
            self.shortcut = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class MiniResNet(nn.Module):
    """ResNet-style CNN for 3x32x32 inputs."""

    def __init__(self, widths: tuple[int, ...] = (32, 64, 128), num_classes: int = 10) -> None:
        super().__init__()
        self.stem = nn.Conv2d(3, widths[0], 3, 1, 1, bias=False)
        self.stem_bn = nn.BatchNorm2d(widths[0])
        layers: list[nn.Module] = []
        cin = widths[0]
        for i, w in enumerate(widths):
            layers.append(BasicBlock(cin, w, 1 if i == 0 else 2))
            cin = w
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(cin, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.stem_bn(self.stem(x)))
        x = self.layers(x)
        return self.fc(torch.flatten(F.adaptive_avg_pool2d(x, 1), 1))


# --------------------------------------------------------------------------- MLP


class EdgeMLP(nn.Module):
    """Small control/regression MLP of the kind deployed on microcontrollers."""

    def __init__(self, in_dim: int = 24, hidden: int = 128, out_dim: int = 8) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.fc3 = nn.Linear(hidden, hidden // 2)
        self.out = nn.Linear(hidden // 2, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = self.norm(F.relu(self.fc2(x)))
        x = F.relu(self.fc3(x))
        return self.out(x)


# --------------------------------------------------------------------------- data + registry


def smooth_images(n: int, gen: torch.Generator, size: int = 32) -> torch.Tensor:
    """Spatially correlated random images (low-pass noise), standardized per channel."""
    x = torch.randn((n, 3, size, size), generator=gen)
    for _ in range(2):
        x = F.avg_pool2d(x, 5, stride=1, padding=2, count_include_pad=False)
    x = x + 0.1 * torch.randn(x.shape, generator=gen)
    return (x - x.mean(dim=(0, 2, 3), keepdim=True)) / x.std(dim=(0, 2, 3), keepdim=True)


def sensor_features(n: int, gen: torch.Generator, dim: int = 24) -> torch.Tensor:
    """Unnormalized sensor readings: a few channels have 10-50x larger scale."""
    scales = torch.ones(dim)
    scales[: max(1, dim // 8)] = torch.linspace(10, 50, max(1, dim // 8))
    latent = torch.randn((n, 6), generator=gen)
    mix = torch.randn((6, dim), generator=gen) / 6**0.5
    noise = 0.3 * torch.randn((n, dim), generator=gen)
    return (latent @ mix + noise) * scales


@dataclass
class BenchmarkSetup:
    """A model plus its calibration and evaluation inputs."""

    name: str
    model: nn.Module
    calib: torch.Tensor
    eval: torch.Tensor
    description: str


def build_transformer(seed: int = 0, small: bool = False) -> BenchmarkSetup:
    gen = torch.Generator().manual_seed(seed)
    dim, depth, ff, seq = (64, 2, 128, 16) if small else (128, 4, 512, 32)
    model = OutlierTransformer(dim=dim, depth=depth, heads=4, ff_dim=ff, seq_len=seq)
    model.init_weights(gen)
    n_out = max(2, dim // 32)
    channels = torch.randperm(dim, generator=gen)[:n_out].tolist()
    gains = [60.0, 8.0, 30.0, 4.0][:depth] if depth <= 4 else [20.0] * depth
    model.inject_outliers(channels, gains, gen)
    model.eval()
    calib = torch.randint(0, 512, (32 if small else 64, seq), generator=gen)
    evals = torch.randint(0, 512, (32 if small else 256, seq), generator=gen)
    return BenchmarkSetup(
        "transformer",
        model,
        calib,
        evals,
        f"Pre-norm Transformer encoder (d={dim}, depth={depth}) with {n_out} outlier channels",
    )


@torch.no_grad()
def warm_batchnorm(model: nn.Module, data: torch.Tensor, steps: int = 20) -> None:
    """Populate BatchNorm running statistics from data (momentum=None: exact average)."""
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    for bn in bns:
        bn.reset_running_stats()
        bn.momentum = None
    model.train()
    for _ in range(steps):
        model(data)
    model.eval()


def build_resnet(seed: int = 0, small: bool = False) -> BenchmarkSetup:
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    widths = (8, 16) if small else (32, 64, 128)
    model = MiniResNet(widths=widths)
    size = 16 if small else 32
    warm_batchnorm(model, smooth_images(64, gen, size), steps=2 if small else 10)
    calib = smooth_images(16 if small else 32, gen, size)
    evals = smooth_images(16 if small else 128, gen, size)
    return BenchmarkSetup(
        "resnet", model, calib, evals, f"Residual CNN (widths={widths}) on {size}x{size} images"
    )


def build_mlp(seed: int = 0, small: bool = False) -> BenchmarkSetup:
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    hidden = 32 if small else 128
    model = EdgeMLP(hidden=hidden).eval()
    calib = sensor_features(64 if small else 256, gen)
    evals = sensor_features(64 if small else 1024, gen)
    return BenchmarkSetup(
        "mlp", model, calib, evals, f"Edge control MLP (hidden={hidden}) on raw sensor features"
    )


BENCHMARKS: dict[str, Callable[..., BenchmarkSetup]] = {
    "transformer": build_transformer,
    "resnet": build_resnet,
    "mlp": build_mlp,
}


def build_benchmark(name: str, seed: int = 0, small: bool = False) -> BenchmarkSetup:
    """Build a built-in benchmark model with seeded calibration/evaluation data."""
    try:
        builder = BENCHMARKS[name]
    except KeyError:
        raise ValueError(f"unknown benchmark {name!r}; choose from {sorted(BENCHMARKS)}") from None
    return builder(seed=seed, small=small)
