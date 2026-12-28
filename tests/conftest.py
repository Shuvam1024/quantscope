import pytest
import torch

from quantscope.models import BenchmarkSetup, build_benchmark
from quantscope.profiler import Profiler, ProfileResult, parse_config

torch.set_num_threads(2)


@pytest.fixture(scope="session")
def tiny_transformer() -> BenchmarkSetup:
    return build_benchmark("transformer", seed=0, small=True)


@pytest.fixture(scope="session")
def transformer_profiler(tiny_transformer: BenchmarkSetup) -> Profiler:
    s = tiny_transformer
    profiler = Profiler(s.model, s.calib, s.eval, model_name="transformer")
    profiler.calibrate()
    return profiler


@pytest.fixture(scope="session")
def transformer_profile(transformer_profiler: Profiler) -> ProfileResult:
    configs = [parse_config(c) for c in ("W4A8", "W8A8", "FP16", "W8A8+SQ0.5", "W4A8-pt")]
    return transformer_profiler.profile(configs)
