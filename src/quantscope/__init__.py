"""quantscope: a post-training quantization microscope for PyTorch models.

quantscope tells you *which* layers break under INT8/INT4 post-training
quantization, *why* (activation outliers, weight range, error propagation),
and *what to do about it* (the smallest set of layers to keep in higher
precision for a given memory budget).
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
