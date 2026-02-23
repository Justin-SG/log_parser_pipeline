"""LogGrouper package initializer.

This file exists to ensure the `LogGrouper` directory is recognized as a
Python package when scripts import submodules like `LogGrouper.data_module`.
"""

__all__ = [
    "data_module",
    "preprocess",
    "evaluate_model",
    "evaluate_pairs",
    "pair_models",
]
