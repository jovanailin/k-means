"""Data loading and the two transforms used around k-means."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def load_boston(path: str | Path) -> pd.DataFrame:
    """Read the Boston housing CSV into a DataFrame (506 rows, 14 columns)."""
    return pd.read_csv(path)


class StandardScaler:
    """Standardise features: z = (x - mean) / std, column by column.

    std is the population standard deviation (divides by n). A constant
    column has std = 0; it is left at 0 after centring instead of dividing.
    """

    def fit(self, X: np.ndarray) -> "StandardScaler":
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        self.scale_ = np.where(std > 0, std, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=float) - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        return np.asarray(Z, dtype=float) * self.scale_ + self.mean_


class PCA:
    """Principal component analysis through the SVD of the centred data.

        X - mean = U S V^T
    The rows of V^T are the principal directions, the projection is
        Z = (X - mean) V_k
    and component j explains S_j^2 / sum(S^2) of the total variance.
    Used here only to draw the clusters in two dimensions.
    """

    def __init__(self, n_components: int = 2) -> None:
        self.n_components = n_components

    def fit(self, X: np.ndarray) -> "PCA":
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        _, s, vt = np.linalg.svd(X - self.mean_, full_matrices=False)
        # fix the sign so the largest loading of each component is positive
        signs = np.sign(vt[np.arange(len(vt)), np.argmax(np.abs(vt), axis=1)])
        vt = vt * signs[:, None]
        self.components_ = vt[: self.n_components]
        variance = s**2
        self.explained_variance_ratio_ = (variance / variance.sum())[
            : self.n_components
        ]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=float) - self.mean_) @ self.components_.T

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)
