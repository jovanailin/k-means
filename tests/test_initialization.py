import numpy as np
import pytest

from kmeans import initialize_centroids

METHODS = ("random", "farthest", "k-means++")


@pytest.mark.parametrize("method", METHODS)
def test_centroids_are_distinct_rows_of_the_data(method):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    C = initialize_centroids(X, 5, method, rng=1)
    assert C.shape == (5, 3)
    for c in C:
        assert np.any(np.all(X == c, axis=1))
    assert len(np.unique(C, axis=0)) == 5


@pytest.mark.parametrize("method", METHODS)
def test_seed_makes_it_reproducible(method):
    X = np.random.default_rng(0).normal(size=(30, 2))
    np.testing.assert_array_equal(
        initialize_centroids(X, 4, method, rng=7),
        initialize_centroids(X, 4, method, rng=7),
    )


def test_farthest_picks_the_extremes():
    # on a line, whatever the first pick, the second one is an end point
    X = np.array([[0.0], [1.0], [2.0], [3.0], [10.0]])
    for seed in range(10):
        C = initialize_centroids(X, 2, "farthest", rng=seed).ravel()
        assert C[1] in (0.0, 10.0)


def test_farthest_always_takes_the_outlier():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(size=(50, 2)), [[100.0, 100.0]]])
    for seed in range(10):
        C = initialize_centroids(X, 2, "farthest", rng=seed)
        assert np.any(np.all(C == [100.0, 100.0], axis=1))


def test_kmeans_plus_plus_probabilities():
    # first centroid fixed by the seed; the second is drawn with p ~ D^2.
    # points 0 and 1 on one side, 9 on the other: from 0, D^2 = (0, 1, 81)
    X = np.array([[0.0], [1.0], [9.0]])
    counts = {0.0: 0, 1.0: 0, 9.0: 0}
    n = 0
    for seed in range(3000):
        C = initialize_centroids(X, 2, "k-means++", rng=seed).ravel()
        if C[0] == 0.0:
            counts[C[1]] += 1
            n += 1
    assert counts[0.0] == 0
    assert counts[9.0] / n == pytest.approx(81 / 82, abs=0.02)


def test_kmeans_plus_plus_with_all_points_equal():
    X = np.ones((5, 2))
    C = initialize_centroids(X, 3, "k-means++", rng=0)
    np.testing.assert_array_equal(C, np.ones((3, 2)))


def test_unknown_method_and_bad_k():
    X = np.zeros((3, 2))
    with pytest.raises(ValueError):
        initialize_centroids(X, 2, "nope")
    with pytest.raises(ValueError):
        initialize_centroids(X, 4, "random")
