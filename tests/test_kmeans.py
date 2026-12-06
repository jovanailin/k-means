import numpy as np
import pytest
from sklearn.cluster import KMeans as SkKMeans
from sklearn.metrics import adjusted_rand_score

from kmeans import KMeans, assign_clusters, inertia, update_centroids


def test_assign_clusters_by_hand():
    X = np.array([[0.0, 0.0], [1.0, 0.0], [9.0, 0.0], [10.0, 0.0]])
    centroids = np.array([[0.0, 0.0], [10.0, 0.0]])
    assert assign_clusters(X, centroids).tolist() == [0, 0, 1, 1]


def test_update_centroids_by_hand():
    X = np.array([[0.0, 0.0], [2.0, 0.0], [10.0, 4.0], [10.0, 6.0]])
    labels = np.array([0, 0, 1, 1])
    new = update_centroids(X, labels, np.zeros((2, 2)))
    np.testing.assert_allclose(new, [[1.0, 0.0], [10.0, 5.0]])


def test_four_points_on_a_line():
    # two obvious pairs: centroids 0.5 and 9.5, J = 4 * 0.5^2 = 1
    X = np.array([[0.0], [1.0], [9.0], [10.0]])
    model = KMeans(n_clusters=2, n_init=5, random_state=0).fit(X)
    assert sorted(model.cluster_centers_.ravel().tolist()) == [0.5, 9.5]
    assert model.inertia_ == pytest.approx(1.0)
    assert model.labels_[0] == model.labels_[1] != model.labels_[2]
    assert model.labels_[2] == model.labels_[3]
    assert model.converged_


def test_k_equals_one_is_the_mean():
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 9.0]])
    model = KMeans(n_clusters=1, n_init=1, random_state=0).fit(X)
    np.testing.assert_allclose(model.cluster_centers_[0], X.mean(axis=0))
    assert model.inertia_ == pytest.approx(np.sum((X - X.mean(axis=0)) ** 2))


def test_k_equals_n_gives_zero_inertia():
    X = np.array([[0.0, 0.0], [1.0, 5.0], [7.0, 2.0], [3.0, 3.0]])
    for init in ("random", "farthest", "k-means++"):
        model = KMeans(n_clusters=4, init=init, n_init=1, random_state=0).fit(X)
        assert model.inertia_ == pytest.approx(0.0)
        assert sorted(model.labels_.tolist()) == [0, 1, 2, 3]


def test_empty_cluster_is_refilled():
    # centroid 2 is far from everything, so it gets no points
    X = np.array([[0.0, 0.0], [0.0, 1.0], [5.0, 0.0], [5.0, 1.0], [9.0, 0.5]])
    centroids = np.array([[0.0, 0.5], [6.0, 0.5], [100.0, 100.0]])
    labels = assign_clusters(X, centroids)
    assert 2 not in labels
    new = update_centroids(X, labels, centroids)
    assert np.all(np.isfinite(new))
    # the point farthest from its centroid, (9, 0.5), becomes the new centroid
    np.testing.assert_allclose(new[2], [9.0, 0.5])
    np.testing.assert_allclose(new[1], [5.0, 0.5])
    assert np.bincount(labels, minlength=3).tolist() == [2, 2, 1]


def test_duplicate_points_do_not_produce_nan():
    X = np.array([[1.0, 1.0]] * 6 + [[4.0, 4.0]] * 2)
    for init in ("random", "farthest", "k-means++"):
        model = KMeans(n_clusters=3, init=init, n_init=3, random_state=0).fit(X)
        assert np.all(np.isfinite(model.cluster_centers_))
        assert model.inertia_ == pytest.approx(0.0)


def test_inertia_never_increases(boston_scaled):
    for seed in range(5):
        model = KMeans(n_clusters=4, init="random", n_init=1, random_state=seed)
        history = model.fit(boston_scaled).inertia_history_
        assert np.all(np.diff(history) <= 1e-9)
        assert model.inertia_ <= history[-1] + 1e-9


def test_labels_and_inertia_match_returned_centroids(boston_scaled):
    # also when the run is cut off by max_iter
    model = KMeans(n_clusters=5, n_init=1, max_iter=2, random_state=0)
    model.fit(boston_scaled)
    assert not model.converged_
    np.testing.assert_array_equal(
        model.labels_, assign_clusters(boston_scaled, model.cluster_centers_)
    )
    assert model.inertia_ == pytest.approx(
        inertia(boston_scaled, model.cluster_centers_, model.labels_)
    )


def test_converged_centroids_are_cluster_means(boston_scaled):
    model = KMeans(n_clusters=3, n_init=3, tol=0.0, random_state=0).fit(boston_scaled)
    assert model.converged_
    for j in range(3):
        np.testing.assert_allclose(
            model.cluster_centers_[j],
            boston_scaled[model.labels_ == j].mean(axis=0),
            atol=1e-12,
        )


def test_same_seed_same_result(boston_scaled):
    a = KMeans(n_clusters=3, random_state=42).fit(boston_scaled)
    b = KMeans(n_clusters=3, random_state=42).fit(boston_scaled)
    np.testing.assert_array_equal(a.labels_, b.labels_)
    assert a.inertia_ == b.inertia_


def test_more_restarts_never_worse(boston_scaled):
    model = KMeans(n_clusters=6, init="random", n_init=15, random_state=1)
    model.fit(boston_scaled)
    assert len(model.inertia_per_init_) == 15
    assert model.inertia_ == pytest.approx(model.inertia_per_init_.min())


def test_predict_matches_training_labels_and_new_points(blobs):
    X, _ = blobs
    model = KMeans(n_clusters=3, random_state=0).fit(X)
    np.testing.assert_array_equal(model.predict(X), model.labels_)
    new = model.predict(np.array([[0.2, -0.1], [9.8, 0.3]]))
    assert new[0] == model.labels_[0] and new[1] == model.labels_[50]
    assert model.transform(X).shape == (150, 3)


def test_recovers_blobs(blobs):
    X, y = blobs
    for init in ("random", "farthest", "k-means++"):
        labels = KMeans(n_clusters=3, init=init, random_state=0).fit_predict(X)
        assert adjusted_rand_score(y, labels) == 1.0


def test_accepts_dataframe(blobs):
    import pandas as pd

    X, _ = blobs
    a = KMeans(n_clusters=3, random_state=0).fit(pd.DataFrame(X))
    b = KMeans(n_clusters=3, random_state=0).fit(X)
    np.testing.assert_array_equal(a.labels_, b.labels_)


def test_invalid_arguments():
    X = np.zeros((4, 2))
    with pytest.raises(ValueError):
        KMeans(n_clusters=5).fit(X)
    with pytest.raises(ValueError):
        KMeans(n_clusters=2, init="nope").fit(X)
    with pytest.raises(ValueError):
        KMeans(n_clusters=2).fit(np.array([[np.nan, 1.0], [0.0, 1.0]]))
    with pytest.raises(RuntimeError):
        KMeans().predict(X)


# --- comparison with scikit-learn -----------------------------------------


def test_same_start_same_result_as_sklearn(boston_scaled):
    """From identical starting centroids both must reach the same optimum."""
    rng = np.random.default_rng(3)
    for k in (2, 3, 5):
        start = boston_scaled[rng.choice(len(boston_scaled), k, replace=False)]

        centroids = start.copy()
        for _ in range(300):
            labels = assign_clusters(boston_scaled, centroids)
            new = update_centroids(boston_scaled, labels, centroids)
            done = np.max(np.abs(new - centroids)) == 0.0
            centroids = new
            if done:
                break

        sk = SkKMeans(n_clusters=k, init=start, n_init=1, tol=0.0, max_iter=300)
        sk.fit(boston_scaled)
        np.testing.assert_allclose(centroids, sk.cluster_centers_, atol=1e-8)
        np.testing.assert_array_equal(labels, sk.labels_)
        assert inertia(boston_scaled, centroids, labels) == pytest.approx(sk.inertia_)


@pytest.mark.parametrize("k", [2, 3])
def test_best_of_many_restarts_matches_sklearn(boston_scaled, k):
    ours = KMeans(n_clusters=k, n_init=20, random_state=0).fit(boston_scaled)
    sk = SkKMeans(n_clusters=k, n_init=20, random_state=0).fit(boston_scaled)
    assert ours.inertia_ == pytest.approx(sk.inertia_, rel=1e-6)
    assert adjusted_rand_score(ours.labels_, sk.labels_) == pytest.approx(1.0)
