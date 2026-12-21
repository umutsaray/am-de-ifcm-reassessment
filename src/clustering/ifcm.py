from __future__ import annotations

import numpy as np

from src.clustering.fcm import (
    EPSILON,
    ClusteringResult,
    centers_from_memberships,
    fcm_objective,
    initialize_memberships,
    memberships_from_centers,
    squared_distances,
)


def intuitionistic_degrees(
    memberships: np.ndarray,
    alpha: float = 0.5,
    beta: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    memberships = np.clip(memberships, EPSILON, 1.0)
    non_memberships = (1.0 - memberships) / (1.0 + beta * memberships + EPSILON)
    non_memberships = np.clip(non_memberships, 0.0, 1.0 - memberships)
    hesitation = np.clip(1.0 - memberships - non_memberships, 0.0, 1.0)
    effective = np.clip(memberships + alpha * hesitation, EPSILON, 1.0)
    effective = effective / effective.sum(axis=1, keepdims=True)
    return non_memberships, hesitation, effective


def intuitionistic_objective(
    X: np.ndarray,
    centers: np.ndarray,
    memberships: np.ndarray,
    m: float = 2.0,
    alpha: float = 0.5,
    beta: float = 0.5,
) -> float:
    _, _, effective = intuitionistic_degrees(memberships, alpha=alpha, beta=beta)
    return float(np.sum((effective**m) * squared_distances(X, centers)))


class IntuitionisticFuzzyCMeans:
    def __init__(
        self,
        n_clusters: int,
        m: float = 2.0,
        alpha: float = 0.5,
        beta: float = 0.5,
        max_iter: int = 300,
        tol: float = 1e-5,
        random_state: int = 42,
        init_centers: np.ndarray | None = None,
    ) -> None:
        if m <= 1.0:
            raise ValueError("Fuzzification factor m must be greater than 1.")
        self.n_clusters = n_clusters
        self.m = m
        self.alpha = alpha
        self.beta = beta
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.init_centers = init_centers

    def fit(self, X: np.ndarray) -> "IntuitionisticFuzzyCMeans":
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
            _, hesitation, effective = intuitionistic_degrees(memberships, alpha=self.alpha, beta=self.beta)
            weights = np.maximum(effective, EPSILON) ** self.m
            centers = (weights.T @ X) / np.maximum(weights.sum(axis=0)[:, None], EPSILON)
            memberships = memberships_from_centers(X, centers, self.m)
            objective = intuitionistic_objective(
                X,
                centers,
                memberships,
                m=self.m,
                alpha=self.alpha,
                beta=self.beta,
            )
            convergence.append(objective)
            if previous is not None and abs(previous - objective) <= self.tol:
                break
            previous = objective

        non_memberships, hesitation, effective = intuitionistic_degrees(memberships, alpha=self.alpha, beta=self.beta)
        self.centers_ = centers
        self.memberships_ = memberships
        self.non_memberships_ = non_memberships
        self.hesitation_ = hesitation
        self.effective_memberships_ = effective
        self.labels_ = np.argmax(effective, axis=1)
        self.convergence_ = convergence
        self.n_iter_ = len(convergence)
        self.fcm_objective_ = fcm_objective(X, centers, memberships, self.m)
        self.objective_ = convergence[-1] if convergence else intuitionistic_objective(
            X,
            centers,
            memberships,
            m=self.m,
            alpha=self.alpha,
            beta=self.beta,
        )
        return self

    def fit_predict(self, X: np.ndarray) -> ClusteringResult:
        self.fit(X)
        return ClusteringResult(
            labels=self.labels_,
            centers=self.centers_,
            memberships=self.effective_memberships_,
            convergence=self.convergence_,
            n_iter=self.n_iter_,
            extra={
                "m": self.m,
                "alpha": self.alpha,
                "beta": self.beta,
                "final_objective": float(self.objective_),
                "objective_type": "intuitionistic_objective",
                "fcm_objective": self.fcm_objective_,
            },
        )
