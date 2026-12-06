# K-means clustering from scratch

K-means implemented with NumPy only, as a small tested package, and run on the Boston housing data.
I wrote it to understand what a library does when I call `KMeans(n_clusters=3).fit(X)`: where the centroids
start, what happens to a cluster that loses all its points, when the loop stops, and why the answer changes from
run to run. scikit-learn is used only in the tests and in the notebook, as a reference to compare against.

## What the algorithm is

K-means splits n points into k groups so that each point is close to the centre (centroid) of its group.
It minimises the within-cluster sum of squares, also called inertia:

    J = sum over points i of ||x_i - mu_c(i)||^2

where c(i) is the cluster of point i and mu_j is the centroid of cluster j. Lloyd's algorithm repeats two steps:

    assignment:  c(i) = argmin_j ||x_i - mu_j||^2        each point goes to its nearest centroid
    update:      mu_j = mean of the points with c(i) = j each centroid moves to the mean of its points

Neither step can increase J, so J goes down until nothing changes. The end point is a local minimum that depends
on the starting centroids, so the whole procedure is repeated from several starts and the lowest J is kept.

## How the implementation is organised

| Module | What is in it |
|---|---|
| `kmeans/kmeans.py` | `assign_clusters`, `update_centroids` (the two steps, with the empty-cluster repair) and the `KMeans` class: `fit`, `predict`, `fit_predict`, `transform` |
| `kmeans/initialization.py` | three ways to choose the starting centroids: `random`, `farthest` and `k-means++` |
| `kmeans/metrics.py` | `pairwise_sq_distances`, `inertia`, `silhouette_score` |
| `kmeans/preprocessing.py` | `load_boston`, `StandardScaler` and a small `PCA` (SVD), used for scaling and for the 2D picture |

```python
import numpy as np
from kmeans import KMeans, StandardScaler, load_boston

raw = load_boston("data/boston.csv")
X = StandardScaler().fit_transform(raw.drop(columns="MEDV").to_numpy())

model = KMeans(n_clusters=3, init="k-means++", n_init=20, random_state=0).fit(X)
model.labels_, model.cluster_centers_, model.inertia_, model.n_iter_, model.converged_
```

Details that are decided in the code:

- **Initialisation.** `random` takes k different rows. `farthest` takes one random row and then always the row
  farthest from the centroids chosen so far. `k-means++` takes one random row and then draws each next row with
  probability proportional to D(x)^2, the squared distance to the nearest centroid chosen so far.
- **Empty clusters.** A cluster with no points has no mean (0 / 0). Its centroid is moved onto the point that is
  currently farthest from its own centroid.
- **Convergence.** A run stops when no centroid coordinate moves by more than `tol` (default 1e-4), or after
  `max_iter` rounds. Labels and inertia are always recomputed for the centroids that are returned.
- **Restarts.** `n_init` runs from different starts, the one with the lowest inertia is kept. The inertia of every
  restart is stored in `inertia_per_init_`, and the inertia of every iteration of the best run in `inertia_history_`.

## Results on the Boston housing data

506 census tracts. I cluster on the 13 descriptive columns, after `log1p` on the four skewed ones (`CRIM`, `ZN`,
`DIS`, `LSTAT`) and standardisation. The median home value `MEDV` is left out and used afterwards as a check.
All numbers below are printed by `notebooks/walkthrough.ipynb`.

**Final model, k = 3, k-means++, 20 restarts**

| | From scratch | scikit-learn |
|---|---|---|
| Inertia | 3222.105 | 3222.105 |
| Cluster sizes | 131 / 221 / 154 | 131 / 221 / 154 |
| Silhouette | 0.2809 | 0.2809 |

The adjusted Rand index between the two labelings is 1.0 and the largest centroid difference is 8.4e-15.
Started from identical centroids with `tol = 0`, the two implementations label every point the same for
k = 2, 3, 5 and 8, with centroid differences below 1e-14.

**The clusters**

| Cluster | Tracts | Median crime rate | Median tax | Median age of housing | Median home value (MEDV, $1000s) |
|---|---|---|---|---|---|
| 0 | 154 | 7.92 | 666 | 94.95 | 14.75 |
| 1 | 221 | 0.22 | 307 | 78.30 | 21.50 |
| 2 | 131 | 0.06 | 293 | 32.20 | 25.00 |

`MEDV` was not shown to the algorithm, and the cluster label still explains 26.1% of its variance.

**Choosing k**

| k | Inertia | Drop from k-1 | Silhouette |
|---|---|---|---|
| 1 | 6578.0 | | |
| 2 | 3927.0 | 40.3% | 0.381 |
| 3 | 3222.1 | 17.9% | 0.281 |
| 4 | 2823.9 | 12.4% | 0.287 |
| 5 | 2492.9 | 11.7% | 0.299 |
| 6 | 2186.7 | 12.3% | 0.316 |

There is no sharp elbow. Both the inertia drop and the silhouette say that the strongest structure is a split into
two groups. I kept k = 3 from my first version because the third group is easy to describe, but that is a
judgement call and not something the data insists on.

**Initialisation and restarts (200 single runs each, k = 3)**

| Init | Median starting inertia | Median final inertia | Worst final inertia | Runs within 0.1% of the best |
|---|---|---|---|---|
| random | 6267.9 | 3230.7 | 3552.4 | 40.0% |
| farthest | 8564.6 | 3506.2 | 3585.3 | 5.5% |
| k-means++ | 6079.8 | 3230.7 | 5931.8 | 38.5% |

On this data k-means++ is not better than random rows, and the farthest-point rule is clearly worse for k = 3.
What helps is restarting: the best of 10 restarts is within 0.1% of the best solution in about 99% of simulated
experiments for k = 3. For k = 8 a single run gets there in 6 to 8% of cases and 20 restarts in 71 to 80%.

The worst k-means++ run (inertia 5931.8, sizes 10 / 471 / 25) is a real local minimum. `CHAS` is a 0/1 flag that is 1
for 35 tracts. After standardisation those rows are 3.94 units away from everything else on that axis, two starting
centroids landed among them and split the 35 tracts between themselves, and the third kept the other 471.

**Scaling**

Before scaling, `TAX` and `B` together hold more than 97% of the total variance of the features (75.4% and 22.1%). K-means on the unscaled features gives
clusters of 366 / 102 / 38 tracts that follow those two columns, and the adjusted Rand index against the scaled
clustering is 0.396.

## What changed from the first version

The first version was one notebook. The loop itself (assign to the nearest centroid, move to the mean, stop when
the centroids stop moving) was correct and I kept it. These are the things I fixed around it.

| First version | Problem | Now |
|---|---|---|
| WCSS was computed on the `CRIM` column only | It is not the quantity k-means minimises. On that data the solution with the lowest real inertia (2,766,086) had the highest one-column value (96.827), and worse solutions (3,949,311) scored 90.67 | `inertia` sums over all features, and is tested by hand |
| The random vs farthest comparison ran on the unscaled table | `TAX` and `B` decided every distance, so the comparison said little about the other columns | Features are standardised before clustering, and the effect of skipping it is shown |
| One run per method, no seed | Both methods printed the same WCSS and the result changed on every execution, so the comparison could not separate them | `random_state`, `n_init` restarts, and a comparison over 200 runs per method |
| Three different inputs | k-means was run on 6 principal components, evaluated on the unscaled table, and plotted after a new run on 3 principal components, so the charts did not show the clusters that were evaluated | One clustering in the standardised feature space. PCA is used only to draw those same labels in 2D |
| The number of principal components was 14 minus the number of columns with any correlation above 0.7 | That count does not say how many components are needed, and the correlations were taken before the cleaning step | No PCA before clustering |
| Empty clusters were not handled | The mean of zero rows is NaN, and a NaN centroid can never satisfy the stopping rule. It did not happen on this data, but nothing prevented it | The empty centroid is moved onto the point farthest from its centroid |
| After `max_iter` the returned labels belonged to the previous centroids | Labels and centroids could disagree, and there was no way to see whether the run had converged | Labels and inertia are recomputed at the end. `converged_` and `n_iter_` are stored |
| `farthest` was the only alternative to random | It is deterministic after the first pick and always selects the most extreme rows | Kept for comparison, and `k-means++` added as the default |
| The functions needed a DataFrame, although the docstring also promised arrays | `kmeans(array, k)` failed with an AttributeError | Everything works on NumPy arrays. DataFrames are converted |
| k = 3 was fixed without a check | | Elbow curve and silhouette for k = 1 to 10 |
| Distances came from `scipy.cdist`, scaling and PCA from scikit-learn | Not a problem, but not from scratch | Distances, scaler and PCA are written in NumPy and tested against scikit-learn |
| An IQR filter removed 6 rows, and `MEDV` was one of the clustering features | The filter was applied feature by feature, so each step changed the quantiles of the next. Clustering on the target makes it useless as a check | All 506 rows are kept (the log transform already handles the skew) and `MEDV` is held out |
| No tests | | 39 tests: hand-checked cases and comparisons with scikit-learn |

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,notebook]"

pytest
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
