# K-means clustering from scratch

K-means implemented with NumPy only, as a small tested package, and run on the Boston housing data.
It has three ways to choose the starting centroids (`random`, `farthest`, `k-means++`), restarts, and a repair for
empty clusters. scikit-learn is used only in the tests and in the notebook, as a reference to compare against.

Read the full explanation in the blog post
[K-means clustering from scratch in Python with NumPy](https://jovanailin.github.io/posts/learn/05-k-means/).
For a step-by-step run with outputs, open [notebooks/walkthrough.ipynb](notebooks/walkthrough.ipynb).

## Results

506 census tracts, clustered on the 13 descriptive columns after `log1p` on `CRIM`, `ZN`, `DIS`, `LSTAT` and
standardisation. The median home value `MEDV` is left out and used afterwards as a check.

- With k = 3, k-means++ and 20 restarts, the result matches scikit-learn: inertia 3222.105, cluster sizes
  131 / 221 / 154, silhouette 0.2809, adjusted Rand index 1.0.
- `MEDV` was not shown to the algorithm, and the cluster label still explains 26.1% of its variance.
- k = 3 is a judgement call. The inertia drop and the silhouette both say the strongest structure is a split into
  two groups. I use three because the third group is easy to describe.

## Usage

```python
import numpy as np
from kmeans import KMeans, StandardScaler, load_boston

raw = load_boston("data/boston.csv")
X = StandardScaler().fit_transform(raw.drop(columns="MEDV").to_numpy())

model = KMeans(n_clusters=3, init="k-means++", n_init=20, random_state=0).fit(X)
model.labels_, model.cluster_centers_, model.inertia_, model.n_iter_, model.converged_
```

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,notebook]"

pytest                   # 39 tests
jupyter notebook notebooks/walkthrough.ipynb
```

## Layout

```
data/boston.csv              Boston housing data (506 rows, 14 columns)
src/kmeans/kmeans.py         the two steps and the KMeans class
src/kmeans/initialization.py random, farthest, k-means++
src/kmeans/metrics.py        distances, inertia, silhouette
src/kmeans/preprocessing.py  loader, StandardScaler, PCA
tests/                       pytest suite
notebooks/walkthrough.ipynb  step by step run, with outputs
pyproject.toml
```

## A note on the data

The Boston housing data is a standard teaching dataset, but it is old (1970 census) and scikit-learn removed it in
version 1.2 because of the column `B`, which encodes the share of Black residents through a formula built on a
questionable assumption. I use it here only to show how the algorithm behaves, with `B` treated as one more numeric
column. The clusters should not be read as a statement about neighbourhoods.
