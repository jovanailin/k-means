"""K-means clustering (Lloyd's algorithm)."""

from __future__ import annotations

import numpy as np

from .initialization import initialize_centroids
from .metrics import inertia, pairwise_sq_distances


def assign_clusters(X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Assignment step: each point goes to its nearest centroid.

        c(i) = argmin_j ||x_i - mu_j||^2

    Ties go to the centroid with the smaller index.
    """
    return np.argmin(pairwise_sq_distances(X, centroids), axis=1)


def update_centroids(
    X: np.ndarray, labels: np.ndarray, centroids: np.ndarray
) -> np.ndarray:
    """Update step: each centroid moves to the mean of its points.

        mu_j = (1 / |C_j|) * sum_{i in C_j} x_i

    A cluster with no points has no mean. Such a centroid is moved onto the
    point that is currently farthest from its own centroid (the point that
    contributes most to the inertia), and that point is taken out of its old
    cluster. `labels` is modified in place when this happens.
    """
    X = np.asarray(X, dtype=float)
    k = len(centroids)
    counts = np.bincount(labels, minlength=k)
    empty = np.flatnonzero(counts == 0)

    if len(empty):
        diff = X - centroids[labels]
        d2 = np.sum(diff * diff, axis=1)
        for j in empty:
            # only take points from clusters that keep at least one member
            donors = np.bincount(labels, minlength=k)[labels] > 1
            i = int(np.argmax(np.where(donors, d2, -1.0)))
            labels[i] = j
            d2[i] = 0.0
        counts = np.bincount(labels, minlength=k)

    sums = np.zeros((k, X.shape[1]))
    np.add.at(sums, labels, X)
    return sums / counts[:, None]


class KMeans:
    """K-means clustering.

    Minimises the within-cluster sum of squares
        J = sum_i ||x_i - mu_{c(i)}||^2
    by alternating two steps until the centroids stop moving:
        1. assignment: c(i) = argmin_j ||x_i - mu_j||^2
        2. update:     mu_j = mean of the points with c(i) = j
    Neither step can increase J, so J goes down monotonically, but only to a
    local minimum that depends on the starting centroids. The whole procedure
    is therefore repeated `n_init` times and the run with the lowest J is kept.

    Parameters
    ----------
    n_clusters : number of clusters k.
    init : "k-means++", "random" or "farthest".
    n_init : number of restarts from different starting centroids.
    max_iter : maximum number of assignment/update rounds per restart.
    tol : a run has converged when no centroid coordinate moved by more
        than tol:  max |mu_new - mu_old| <= tol.
    random_state : seed for the starting centroids.

    Attributes (after fit)
    ----------------------
    cluster_centers_ : (k, n_features) centroids of the best run.
    labels_ : (n_samples,) cluster index of every training point.
    inertia_ : J of the best run.
    n_iter_ : rounds used by the best run.
    converged_ : whether the best run met the tolerance before max_iter.
    inertia_history_ : J after every assignment step of the best run.
    inertia_per_init_ : final J of every restart.
    """

    def __init__(
        self,
        n_clusters: int = 3,
        init: str = "k-means++",
        n_init: int = 10,
        max_iter: int = 300,
        tol: float = 1e-4,
        random_state: int | None = None,
    ) -> None:
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def _single_run(self, X: np.ndarray, rng: np.random.Generator) -> dict:
        """One run of Lloyd's algorithm from one set of starting centroids."""
        centroids = initialize_centroids(X, self.n_clusters, self.init, rng)
        history: list[float] = []
        converged = False
        n_iter = 0
        for n_iter in range(1, self.max_iter + 1):
            labels = assign_clusters(X, centroids)
            history.append(inertia(X, centroids, labels))
            new_centroids = update_centroids(X, labels, centroids)
            shift = np.max(np.abs(new_centroids - centroids))
            centroids = new_centroids
            if shift <= self.tol:
                converged = True
                break
        # labels and inertia always describe the centroids that are returned
        labels = assign_clusters(X, centroids)
        return {
            "centroids": centroids,
            "labels": labels,
            "inertia": inertia(X, centroids, labels),
            "n_iter": n_iter,
            "converged": converged,
            "history": history,
        }

    def fit(self, X: np.ndarray) -> "KMeans":
        """Run k-means n_init times on X (n_samples, n_features), keep the best."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array (n_samples, n_features)")
        if not np.all(np.isfinite(X)):
            raise ValueError("X contains NaN or infinite values")
        if not 1 <= self.n_clusters <= len(X):
            raise ValueError(
                f"n_clusters must be between 1 and n_samples={len(X)}, "
                f"got {self.n_clusters}"
            )
        if self.n_init < 1 or self.max_iter < 1:
            raise ValueError("n_init and max_iter must be at least 1")

        rng = np.random.default_rng(self.random_state)
        runs = [self._single_run(X, rng) for _ in range(self.n_init)]
        best = min(runs, key=lambda r: r["inertia"])

        self.cluster_centers_ = best["centroids"]
        self.labels_ = best["labels"]
        self.inertia_ = best["inertia"]
        self.n_iter_ = best["n_iter"]
        self.converged_ = best["converged"]
        self.inertia_history_ = np.array(best["history"])
        self.inertia_per_init_ = np.array([r["inertia"] for r in runs])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Index of the nearest fitted centroid for every row of X."""
        if not hasattr(self, "cluster_centers_"):
            raise RuntimeError("call fit before predict")
        return assign_clusters(np.asarray(X, dtype=float), self.cluster_centers_)

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Fit on X and return the labels of its rows."""
        return self.fit(X).labels_

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Euclidean distance from every row of X to every centroid."""
        if not hasattr(self, "cluster_centers_"):
            raise RuntimeError("call fit before transform")
        return np.sqrt(pairwise_sq_distances(X, self.cluster_centers_))
