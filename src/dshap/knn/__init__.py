"""KNN-Shapley valuation (Jia et al., 2019)."""

from __future__ import annotations

from dshap.knn.exact import (
    BACKENDS,
    KNNShapleyError,
    KNNShapleyResult,
    compute_inverse_density_weights,
    compute_training_scarcity_weights,
    knn_ratio_vector,
    knn_shapley,
    rust_backend_available,
)
from dshap.knn.mc import knn_mc_shapley, knn_value_function

__all__ = [
    "BACKENDS",
    "KNNShapleyError",
    "KNNShapleyResult",
    "compute_inverse_density_weights",
    "compute_training_scarcity_weights",
    "knn_mc_shapley",
    "knn_ratio_vector",
    "knn_shapley",
    "knn_value_function",
    "rust_backend_available",
]
