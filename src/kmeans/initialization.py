"""Ways of choosing the starting centroids.

All three pick k rows of the data, so every centroid starts on a real point.
"""

from __future__ import annotations

import numpy as np

from .metrics import pairwise_sq_distances


def init_random(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Pick k different rows uniformly at random."""
    return X[rng.choice(len(X), size=k, replace=False)].copy()


def init_farthest(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Farthest-point initialisation.

    The first centroid is a random row. Each next centroid is the row with
    the largest distance to its nearest centroid chosen so far:
        next = argmax_i  min_j ||x_i - mu_j||^2
    Everything after the first pick is deterministic, and the picks are by
    construction the most extreme points, so outliers get chosen first.
    """
    centroids = [X[rng.integers(len(X))]]
    d2 = pairwise_sq_distances(X, centroids[0][None, :])[:, 0]
    for _ in range(1, k):
        centroids.append(X[int(np.argmax(d2))])
        d2 = np.minimum(d2, pairwise_sq_distances(X, centroids[-1][None, :])[:, 0])
    return np.array(centroids)


def init_kmeans_plus_plus(
    X: np.ndarray, k: int, rng: np.random.Generator
) -> np.ndarray:
    """k-means++ initialisation (Arthur and Vassilvitskii, 2007).

    The first centroid is a random row. Each next centroid is a row drawn
    with probability proportional to its squared distance to the nearest
    centroid chosen so far:
        P(x_i) = D(x_i)^2 / sum_j D(x_j)^2
    This is the random version of the farthest-point rule: far points are
    likely, but a single outlier is not chosen with certainty.
    """
    centroids = [X[rng.integers(len(X))]]
    d2 = pairwise_sq_distances(X, centroids[0][None, :])[:, 0]
    for _ in range(1, k):
        total = d2.sum()
        if total > 0:
            idx = rng.choice(len(X), p=d2 / total)
        else:  # every point coincides with a chosen centroid
            idx = rng.integers(len(X))
        centroids.append(X[idx])
        d2 = np.minimum(d2, pairwise_sq_distances(X, centroids[-1][None, :])[:, 0])
    return np.array(centroids)


_METHODS = {
    "random": init_random,
    "farthest": init_farthest,
    "k-means++": init_kmeans_plus_plus,
}


def initialize_centroids(
    X: np.ndarray,
    k: int,
    method: str = "k-means++",
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """Return k starting centroids, shape (k, n_features).

    method is one of "random", "farthest", "k-means++".
    """
    if method not in _METHODS:
        raise ValueError(
            f"Unsupported initialization method {method!r}; "
            f"choose one of {sorted(_METHODS)}"
        )
    X = np.asarray(X, dtype=float)
    if not 1 <= k <= len(X):
        raise ValueError(f"k must be between 1 and n_samples={len(X)}, got {k}")
    return _METHODS[method](X, k, np.random.default_rng(rng))
