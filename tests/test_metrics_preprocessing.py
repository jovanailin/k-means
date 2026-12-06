import numpy as np
import pytest
from sklearn.decomposition import PCA as SkPCA
from sklearn.metrics import silhouette_score as sk_silhouette
from sklearn.preprocessing import StandardScaler as SkScaler

from kmeans import (
    PCA,
    KMeans,
    StandardScaler,
    inertia,
    pairwise_sq_distances,
    silhouette_score,
)


def test_pairwise_sq_distances_by_hand():
    X = np.array([[0.0, 0.0], [3.0, 4.0]])
    Y = np.array([[0.0, 0.0], [0.0, 4.0], [6.0, 8.0]])
    np.testing.assert_allclose(
        pairwise_sq_distances(X, Y), [[0.0, 16.0, 100.0], [25.0, 9.0, 25.0]]
    )


def test_pairwise_sq_distances_never_negative():
    X = np.random.default_rng(0).normal(size=(200, 13)) * 1e6
    d2 = pairwise_sq_distances(X, X)
    assert d2.min() >= 0.0


def test_inertia_by_hand_uses_all_features():
    X = np.array([[0.0, 0.0], [2.0, 2.0], [10.0, 0.0]])
    centroids = np.array([[1.0, 1.0], [10.0, 0.0]])
    labels = np.array([0, 0, 1])
    # (1 + 1) + (1 + 1) + 0
    assert inertia(X, centroids, labels) == pytest.approx(4.0)


def test_silhouette_by_hand():
    # clusters {0, 1} and {10}: a = 1, b = 10 and 9, single point scores 0
    X = np.array([[0.0], [1.0], [10.0]])
    labels = np.array([0, 0, 1])
    expected = ((10 - 1) / 10 + (9 - 1) / 9 + 0) / 3
    assert silhouette_score(X, labels) == pytest.approx(expected)


def test_silhouette_matches_sklearn(boston_scaled):
    for k in (2, 3, 6):
        labels = KMeans(n_clusters=k, n_init=3, random_state=0).fit_predict(
            boston_scaled
        )
        assert silhouette_score(boston_scaled, labels) == pytest.approx(
            sk_silhouette(boston_scaled, labels), abs=1e-10
        )


def test_silhouette_needs_two_clusters():
    with pytest.raises(ValueError):
        silhouette_score(np.zeros((4, 2)), np.zeros(4, dtype=int))


def test_scaler_by_hand_and_constant_column():
    X = np.array([[1.0, 5.0], [3.0, 5.0]])
    scaler = StandardScaler()
    Z = scaler.fit_transform(X)
    np.testing.assert_allclose(Z, [[-1.0, 0.0], [1.0, 0.0]])
    np.testing.assert_allclose(scaler.inverse_transform(Z), X)


def test_scaler_matches_sklearn():
    X = np.random.default_rng(1).normal(size=(50, 4)) * [1, 10, 100, 0.1]
    np.testing.assert_allclose(
        StandardScaler().fit_transform(X), SkScaler().fit_transform(X)
    )


def test_pca_matches_sklearn(boston_scaled):
    ours = PCA(n_components=3).fit(boston_scaled)
    sk = SkPCA(n_components=3).fit(boston_scaled)
    np.testing.assert_allclose(
        ours.explained_variance_ratio_, sk.explained_variance_ratio_
    )
    # components are defined up to sign
    np.testing.assert_allclose(
        np.abs(ours.transform(boston_scaled)),
        np.abs(sk.transform(boston_scaled)),
        atol=1e-8,
    )
