"""Distances and clustering quality measures."""

from __future__ import annotations

import numpy as np


def pairwise_sq_distances(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Squared Euclidean distance between every row of X and every row of Y.

    Uses the expansion
        ||x - y||^2 = ||x||^2 - 2 x.y + ||y||^2
    so the whole (n, m) matrix comes from one matrix product. Rounding can
    make tiny distances slightly negative, so the result is clipped at 0.
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    d2 = (
        np.sum(X * X, axis=1)[:, None]
        - 2.0 * (X @ Y.T)
        + np.sum(Y * Y, axis=1)[None, :]
    )
    return np.maximum(d2, 0.0)


def inertia(X: np.ndarray, centroids: np.ndarray, labels: np.ndarray) -> float:
    """Within-cluster sum of squares (WCSS), the quantity k-means minimises.

        J = sum_i ||x_i - mu_{c(i)}||^2

    The sum runs over all points and all features. The difference is taken
    directly (not through the expansion above) so the value is exact.
    """
    X = np.asarray(X, dtype=float)
    diff = X - np.asarray(centroids, dtype=float)[np.asarray(labels)]
    return float(np.sum(diff * diff))


def silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    """Mean silhouette coefficient over all points.

    For point i in cluster A:
        a(i) = mean distance from i to the other points of A
        b(i) = smallest mean distance from i to the points of another cluster
        s(i) = (b(i) - a(i)) / max(a(i), b(i))
    A point that is alone in its cluster gets s(i) = 0. The score is in
    [-1, 1]; higher means tighter, better separated clusters.
    Builds the full n x n distance matrix, so it is meant for small data.
    """
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    clusters = np.unique(labels)
    if len(clusters) < 2 or len(clusters) >= len(X):
        raise ValueError("silhouette needs between 2 and n - 1 clusters")

    dist = np.sqrt(pairwise_sq_distances(X, X))
    np.fill_diagonal(dist, 0.0)
    # sums[i, j] = total distance from point i to the points of cluster j
    sums = np.column_stack([dist[:, labels == c].sum(axis=1) for c in clusters])
    sizes = np.array([np.sum(labels == c) for c in clusters])
    own = np.searchsorted(clusters, labels)
    rows = np.arange(len(X))

    own_size = sizes[own]
    a = sums[rows, own] / np.maximum(own_size - 1, 1)
    means = sums / sizes
    means[rows, own] = np.inf
    b = means.min(axis=1)

    s = (b - a) / np.maximum(a, b)
    s[own_size == 1] = 0.0
    return float(np.mean(s))
