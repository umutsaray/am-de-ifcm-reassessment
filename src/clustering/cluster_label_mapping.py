from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def map_clusters_to_labels(y_true: np.ndarray, cluster_labels: np.ndarray) -> tuple[np.ndarray, dict[int, int]]:
    y_true = np.asarray(y_true)
    cluster_labels = np.asarray(cluster_labels)
    true_classes = np.unique(y_true)
    clusters = np.unique(cluster_labels)
    contingency = np.zeros((len(clusters), len(true_classes)), dtype=int)

    for cluster_idx, cluster in enumerate(clusters):
        mask = cluster_labels == cluster
        for class_idx, class_label in enumerate(true_classes):
            contingency[cluster_idx, class_idx] = int(np.sum(y_true[mask] == class_label))

    row_ind, col_ind = linear_sum_assignment(-contingency)
    mapping: dict[int, int] = {}
    for row, col in zip(row_ind, col_ind):
        mapping[int(clusters[row])] = int(true_classes[col])

    global_majority = int(true_classes[np.argmax([np.sum(y_true == label) for label in true_classes])])
    mapped = np.empty_like(y_true)
    for cluster in clusters:
        mask = cluster_labels == cluster
        if int(cluster) in mapping:
            mapped[mask] = mapping[int(cluster)]
        else:
            cluster_counts = [np.sum(y_true[mask] == label) for label in true_classes]
            mapping[int(cluster)] = int(true_classes[np.argmax(cluster_counts)] if np.sum(cluster_counts) else global_majority)
            mapped[mask] = mapping[int(cluster)]
    return mapped, mapping
