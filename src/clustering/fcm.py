from __future__ import annotations

from dataclasses import dataclass

import numpy as np


EPSILON = 1e-12


@dataclass
class ClusteringResult:
    labels: np.ndarray
    centers: np.ndarray
    memberships: np.ndarray | None
    convergence: list[float]
    n_iter: int
    extra: dict


def squared_distances(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
    return np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)


def memberships_from_centers(X: np.ndarray, centers: np.ndarray, m: float = 2.0) -> np.ndarray:
    distances = np.maximum(squared_distances(X, centers), EPSILON)
    inv = distances ** (-1.0 / (m - 1.0))
    memberships = inv / np.sum(inv, axis=1, keepdims=True)

    exact_matches = squared_distances(X, centers) <= EPSILON
    rows_with_exact = exact_matches.any(axis=1)
    if np.any(rows_with_exact):
        memberships[rows_with_exact] = 0.0
        memberships[rows_with_exact, np.argmax(exact_matches[rows_with_exact], axis=1)] = 1.0
    return memberships


def initialize_memberships(n_samples: int, n_clusters: int, random_state: int) -> np.ndarray:
    rng = np.random.default_rng(random_state)
    memberships = rng.random((n_samples, n_clusters))
    return memberships / memberships.sum(axis=1, keepdims=True)


def centers_from_memberships(X: np.ndarray, memberships: np.ndarray, m: float = 2.0) -> np.ndarray:
    weights = np.maximum(memberships, EPSILON) ** m
    return (weights.T @ X) / np.maximum(weights.sum(axis=0)[:, None], EPSILON)


def fcm_objective(X: np.ndarray, centers: np.ndarray, memberships: np.ndarray, m: float = 2.0) -> float:
    return float(np.sum((np.maximum(memberships, EPSILON) ** m) * squared_distances(X, centers)))


class FuzzyCMeans:
    def __init__(
        self,
        n_clusters: int,
        m: float = 2.0,
        max_iter: int = 300,
        tol: float = 1e-5,
        random_state: int = 42,
        init_centers: np.ndarray | None = None,
    ) -> None:
        if m <= 1.0:
            raise ValueError("Fuzzification factor m must be greater than 1.")
        self.n_clusters = n_clusters
        self.m = m
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.init_centers = init_centers

    def fit(self, X: np.ndarray) -> "FuzzyCMeans":
        X = np.asarray(X, dtype=float)
        if self.init_centers is not None:
            centers = np.asarray(self.init_centers, dtype=float)
            memberships = memberships_from_centers(X, centers, self.m)
        else:
            memberships = initialize_memberships(X.shape[0], self.n_clusters, self.random_state)
            centers = centers_from_memberships(X, memberships, self.m)

        convergence: list[float] = []
        previous = None
        for iteration in range(1, self.max_iter + 1):
            centers = centers_from_memberships(X, memberships, self.m)
            memberships = memberships_from_centers(X, centers, self.m)
            objective = fcm_objective(X, centers, memberships, self.m)
            convergence.append(objective)
            if previous is not None and abs(previous - objective) <= self.tol:
                break
            previous = objective

        self.centers_ = centers
        self.memberships_ = memberships
        self.labels_ = np.argmax(memberships, axis=1)
        self.convergence_ = convergence
        self.n_iter_ = len(convergence)
        self.objective_ = convergence[-1] if convergence else fcm_objective(X, centers, memberships, self.m)
        return self

    def fit_predict(self, X: np.ndarray) -> ClusteringResult:
        self.fit(X)
        return ClusteringResult(
            labels=self.labels_,
            centers=self.centers_,
            memberships=self.memberships_,
            convergence=self.convergence_,
            n_iter=self.n_iter_,
            extra={
                "m": self.m,
                "final_objective": float(self.objective_),
                "objective_type": "fcm_objective",
            },
        )
