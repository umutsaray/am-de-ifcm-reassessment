from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)


def compute_clustering_metrics(X: np.ndarray, y_true: np.ndarray, cluster_labels: np.ndarray) -> dict[str, float]:
    labels = np.asarray(cluster_labels)
    unique_count = len(np.unique(labels))
    valid_internal = 1 < unique_count < len(labels)

    metrics = {
        "silhouette": np.nan,
        "davies_bouldin": np.nan,
        "calinski_harabasz": np.nan,
        "adjusted_rand": float(adjusted_rand_score(y_true, labels)),
        "normalized_mutual_info": float(normalized_mutual_info_score(y_true, labels)),
    }
    if valid_internal:
        metrics["silhouette"] = float(silhouette_score(X, labels))
        metrics["davies_bouldin"] = float(davies_bouldin_score(X, labels))
        metrics["calinski_harabasz"] = float(calinski_harabasz_score(X, labels))
    return metrics
