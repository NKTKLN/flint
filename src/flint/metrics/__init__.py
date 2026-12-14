"""Evaluation metrics for flint models."""

from flint.metrics.classification import (
    evaluate_binary_classification,
    evaluate_multiclass_classification,
)

__all__ = ["evaluate_binary_classification", "evaluate_multiclass_classification"]
