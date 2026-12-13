"""Query-weighted KNN-Shapley: uniform equivalence, efficiency, validation."""

from __future__ import annotations

import numpy as np
import pytest

from dshap.knn import KNNShapleyError, knn_shapley
from dshap.knn.exact import compute_inverse_density_weights, compute_training_scarcity_weights


def _brute_nu_w(x, y, q, yq, w, k):
    """Independent nu_w(D) = sum_q w_q * (1/K) * #{top-K labels match}."""
    d = ((q[:, None, :] - x[None, :, :]) ** 2).sum(-1)
    total = 0.0
    for j in range(q.shape[0]):
        top = np.argsort(d[j], kind="stable")[:k]
        total += w[j] * float((y[top] == yq[j]).mean())
    return total


@pytest.fixture
def discrete_problem():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 4))
    y = rng.integers(0, 3, 300)
    q = rng.normal(size=(40, 4))
    yq = rng.integers(0, 3, 40)
    return x, y, q, yq


def test_uniform_weights_match_unweighted(discrete_problem):
    x, y, q, yq = discrete_problem
    base = knn_shapley(x, y, q, yq, k=5, precision="float64")
    weighted = knn_shapley(x, y, q, yq, k=5, precision="float64", query_weights=np.full(40, 1 / 40))
    np.testing.assert_allclose(weighted.phi, base.phi, rtol=0, atol=1e-12)
    assert abs(weighted.nu_full - base.nu_full) < 1e-12


def test_weighted_efficiency_matches_brute_force(discrete_problem):
    x, y, q, yq = discrete_problem
    w = compute_inverse_density_weights(q, 5)
    result = knn_shapley(x, y, q, yq, k=5, precision="float64", query_weights=w)
    expected = _brute_nu_w(x, y, q, yq, w, 5)
    assert abs(result.phi.sum() - expected) < 1e-12
    assert abs(result.nu_full - expected) < 1e-12


def test_weighted_efficiency_with_sybil_dedup():
    rng = np.random.default_rng(1)
    base = rng.normal(size=(200, 3))
    x = np.vstack([base, base[:30]])  # exact duplicates
    y = rng.integers(0, 3, 230).astype(float)
    q = rng.normal(size=(25, 3))
    yq = rng.integers(0, 3, 25).astype(float)
    w = rng.random(25)
    w /= w.sum()
    result = knn_shapley(x, y, q, yq, k=5, precision="float64", sybil_epsilon=0.0, query_weights=w)
    assert abs(result.phi.sum() - result.nu_full) < 1e-12


def test_weighted_efficiency_continuous_utility():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(150, 3))
    y = rng.normal(size=150)
    q = rng.normal(size=(20, 3))
    yq = rng.normal(size=20)
    w = rng.random(20)
    w /= w.sum()
    result = knn_shapley(x, y, q, yq, k=4, precision="float64", utility="l1:1.0", query_weights=w)
    assert abs(result.phi.sum() - result.nu_full) < 1e-12


def test_additive_branch_weights():
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    y = np.array([0, 1, 1])
    q = np.array([[0.2, 0.1], [0.9, 0.9], [0.1, 0.8], [0.5, 0.5]])
    yq = np.array([0, 1, 1, 0])
    uniform = knn_shapley(x, y, q, yq, k=5, query_weights=np.full(4, 0.25))
    plain = knn_shapley(x, y, q, yq, k=5)
    np.testing.assert_allclose(uniform.phi, plain.phi, atol=1e-12)
    w = np.array([0.1, 0.4, 0.3, 0.2])
    weighted = knn_shapley(x, y, q, yq, k=5, query_weights=w)
    assert weighted.branch == "additive"
    assert abs(weighted.phi.sum() - weighted.nu_full) < 1e-12


@pytest.mark.parametrize(
    "weights",
    [
        np.full(40, 0.05),  # sums to 2
        np.r_[-0.1, np.full(39, 1 / 39 + 0.1 / 39)],  # negative entry
        np.full(39, 1 / 39),  # wrong length
        np.r_[np.nan, np.full(39, 1 / 39)],  # not finite
    ],
)
def test_invalid_weights_rejected(discrete_problem, weights):
    x, y, q, yq = discrete_problem
    with pytest.raises(KNNShapleyError):
        knn_shapley(x, y, q, yq, k=5, query_weights=weights)


def test_weights_reject_max_queries(discrete_problem):
    x, y, q, yq = discrete_problem
    with pytest.raises(KNNShapleyError, match="max_queries"):
        knn_shapley(x, y, q, yq, k=5, max_queries=10, query_weights=np.full(40, 1 / 40))


def test_inverse_density_weights_are_a_distribution():
    rng = np.random.default_rng(3)
    dense = rng.normal(0.0, 0.1, size=(30, 2))
    sparse = np.array([[5.0, 5.0], [-5.0, 4.0]])
    w = compute_inverse_density_weights(np.vstack([dense, sparse]), k=5)
    assert w.shape == (32,)
    assert np.all(w >= 0)
    assert abs(w.sum() - 1.0) < 1e-12
    # Isolated queries receive more weight than any dense-cluster query.
    assert w[-1] > w[:30].max()
    assert w[-2] > w[:30].max()


def test_inverse_density_degenerate_inputs():
    np.testing.assert_allclose(compute_inverse_density_weights(np.ones((1, 2))), [1.0])
    same = compute_inverse_density_weights(np.zeros((5, 2)), k=2)
    np.testing.assert_allclose(same, np.full(5, 0.2))


def test_training_scarcity_weights_are_a_distribution():
    rng = np.random.default_rng(4)
    train = rng.normal(0.0, 0.1, size=(200, 2))
    queries = np.array([[0.0, 0.0], [0.05, 0.02], [4.0, 4.0]])
    w = compute_training_scarcity_weights(queries, train, k=10, power=2.0)
    assert w.shape == (3,)
    assert np.all(w >= 0)
    assert abs(w.sum() - 1.0) < 1e-12
    assert w[2] > w[0] and w[2] > w[1]


def test_training_scarcity_matches_power_law():
    rng = np.random.default_rng(5)
    train = rng.normal(size=(100, 3))
    queries = rng.normal(size=(6, 3)) * 2.0
    k, power = 4, 2.0
    d = np.sqrt(((queries[:, None, :] - train[None, :, :]) ** 2).sum(-1))
    mean_k = np.sort(d, axis=1)[:, :k].mean(axis=1)
    expected = mean_k**power
    expected /= expected.sum()
    w = compute_training_scarcity_weights(queries, train, k=k, power=power)
    np.testing.assert_allclose(w, expected, rtol=1e-12, atol=0)


def test_training_scarcity_power_zero_is_uniform():
    rng = np.random.default_rng(6)
    train = rng.normal(size=(50, 2))
    queries = rng.normal(size=(8, 2))
    w = compute_training_scarcity_weights(queries, train, k=5, power=0.0)
    np.testing.assert_allclose(w, np.full(8, 1 / 8), rtol=0, atol=1e-15)


def test_training_scarcity_rejects_bad_inputs():
    train = np.zeros((4, 2))
    queries = np.ones((2, 2))
    with pytest.raises(KNNShapleyError, match="exceeds"):
        compute_training_scarcity_weights(queries, train, k=5)
    with pytest.raises(KNNShapleyError, match="power"):
        compute_training_scarcity_weights(queries, train, k=2, power=-1.0)
    with pytest.raises(KNNShapleyError, match="k must"):
        compute_training_scarcity_weights(queries, train, k=0)
    with pytest.raises(KNNShapleyError, match="dimensions"):
        compute_training_scarcity_weights(queries, np.zeros((4, 3)), k=2)
