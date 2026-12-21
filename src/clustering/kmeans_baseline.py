from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans

from src.clustering.fcm import ClusteringResult


def run_kmeans(X: np.ndarray, n_clusters: int, random_state: int) -> ClusteringResult:
    model = KMeans(n_clusters=n_clusters, n_init=20, random_state=random_state)
    labels = model.fit_predict(X)
    return ClusteringResult(
        labels=labels,
        centers=model.cluster_centers_,
        memberships=None,
        convergence=[float(model.inertia_)],
        n_iter=int(model.n_iter_),
        extra={
            "inertia": float(model.inertia_),
            "final_objective": float(model.inertia_),
            "objective_type": "kmeans_inertia",
        },
    )
