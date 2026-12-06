from pathlib import Path

import numpy as np
import pytest

from kmeans import StandardScaler, load_boston

DATA = Path(__file__).resolve().parents[1] / "data" / "boston.csv"
SKEWED = ["CRIM", "ZN", "DIS", "LSTAT"]


@pytest.fixture(scope="session")
def boston_scaled() -> np.ndarray:
    """The 13 Boston features, log1p on the skewed ones, standardised."""
    df = load_boston(DATA).drop(columns="MEDV")
    df[SKEWED] = np.log1p(df[SKEWED])
    return StandardScaler().fit_transform(df.to_numpy())


@pytest.fixture()
def blobs() -> tuple[np.ndarray, np.ndarray]:
    """Three well separated Gaussian blobs in 2D, 50 points each."""
    rng = np.random.default_rng(0)
    centres = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    X = np.vstack([c + rng.normal(scale=0.5, size=(50, 2)) for c in centres])
    y = np.repeat(np.arange(3), 50)
    return X, y
