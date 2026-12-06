"""K-means clustering implemented from scratch with NumPy."""

from .initialization import (
    init_farthest,
    init_kmeans_plus_plus,
    init_random,
    initialize_centroids,
)
from .kmeans import KMeans, assign_clusters, update_centroids
from .metrics import inertia, pairwise_sq_distances, silhouette_score
from .preprocessing import PCA, StandardScaler, load_boston

__all__ = [
    "KMeans",
    "assign_clusters",
    "update_centroids",
    "initialize_centroids",
    "init_random",
    "init_farthest",
    "init_kmeans_plus_plus",
    "inertia",
    "pairwise_sq_distances",
    "silhouette_score",
    "StandardScaler",
    "PCA",
    "load_boston",
]
