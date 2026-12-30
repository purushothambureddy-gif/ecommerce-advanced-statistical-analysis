"""Supporting package for e-commerce advanced statistical analysis."""

from .data_generator import generate_ecommerce_dataset, write_data_dictionary
from . import statistical_tests
from . import visualization

__all__ = [
    "generate_ecommerce_dataset",
    "write_data_dictionary",
    "statistical_tests",
    "visualization",
]
