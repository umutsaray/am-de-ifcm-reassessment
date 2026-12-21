from __future__ import annotations

import numpy as np

from src.clustering.fcm import ClusteringResult, memberships_from_centers
from src.clustering.ifcm import IntuitionisticFuzzyCMeans, intuitionistic_degrees, intuitionistic_objective


class ParticleSwarmIFCM:
    """PSO initialization of IFCM using flattened cluster-center particles."""

    def __init__(
        self,
        n_clusters: int,
        m: float = 2.0,
        swarm_size: int = 50,
        inertia_weight: float = 0.7,
        cognitive_coefficient: float = 1.5,
        social_coefficient: float = 1.5,
        max_iterations: int = 100,
        convergence_tolerance: float = 0.001,
        patience: int = 5,
        random_state: int = 42,
        ifcm_alpha: float = 0.5,
        ifcm_beta: float = 0.5,
        refine: bool = False,
        local_max_iter: int = 300,
        force_full_budget: bool = False,
    ) -> None:
        self.n_clusters = n_clusters
        self.m = m
        self.swarm_size = swarm_size
        self.inertia_weight = inertia_weight
        self.cognitive_coefficient = cognitive_coefficient
        self.social_coefficient = social_coefficient
        self.max_iterations = max_iterations
        self.convergence_tolerance = convergence_tolerance
        self.patience = patience
        self.random_state = random_state
        self.ifcm_alpha = ifcm_alpha
        self.ifcm_beta = ifcm_beta
        self.refine = refine
        self.local_max_iter = local_max_iter
        self.force_full_budget = force_full_budget

    def fit(self, X: np.ndarray) -> "ParticleSwarmIFCM":
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.random_state)
        n_features = X.shape[1]
        vector_size = self.n_clusters * n_features
        lower = np.tile(X.min(axis=0), self.n_clusters)
        upper = np.tile(X.max(axis=0), self.n_clusters)
        upper[upper <= lower] = lower[upper <= lower] + 1e-6
        span = upper - lower

        positions = self._initialize_swarm(X, rng, lower, upper)
        velocities = rng.uniform(-0.1 * span, 0.1 * span, size=(self.swarm_size, vector_size))
        self.fitness_evaluations_ = 0
        fitness = np.array([self._fitness(X, particle) for particle in positions])
        personal_best_positions = positions.copy()
        personal_best_fitness = fitness.copy()
        best_index = int(np.argmin(fitness))
        global_best_position = positions[best_index].copy()
        global_best_fitness = float(fitness[best_index])
        history = [{"iteration": 0, "best_fitness": global_best_fitness,
                    "mean_swarm_fitness": float(np.mean(fitness)),
                    "std_swarm_fitness": float(np.std(fitness, ddof=0))}]

        stagnant = 0
        early_stopped = False
        max_fitness_evaluations = self.swarm_size * self.max_iterations
        for iteration in range(1, self.max_iterations):
            previous_best = global_best_fitness
            r1 = rng.random((self.swarm_size, vector_size))
            r2 = rng.random((self.swarm_size, vector_size))
            velocities = (
                self.inertia_weight * velocities
                + self.cognitive_coefficient * r1 * (personal_best_positions - positions)
                + self.social_coefficient * r2 * (global_best_position - positions)
            )
            positions = np.clip(positions + velocities, lower, upper)
            fitness = np.array([self._fitness(X, particle) for particle in positions])
            improved = fitness < personal_best_fitness
            personal_best_positions[improved] = positions[improved]
            personal_best_fitness[improved] = fitness[improved]
            best_index = int(np.argmin(personal_best_fitness))
            if personal_best_fitness[best_index] < global_best_fitness:
                global_best_fitness = float(personal_best_fitness[best_index])
                global_best_position = personal_best_positions[best_index].copy()
            history.append({"iteration": iteration, "best_fitness": global_best_fitness,
                            "mean_swarm_fitness": float(np.mean(fitness)),
                            "std_swarm_fitness": float(np.std(fitness, ddof=0))})
            stagnant = stagnant + 1 if abs(previous_best - global_best_fitness) <= self.convergence_tolerance else 0
            if not self.force_full_budget and iteration >= self.patience and stagnant >= self.patience:
                early_stopped = True
                break

        pso_centers = global_best_position.reshape(self.n_clusters, n_features)
        memberships = memberships_from_centers(X, pso_centers, self.m)
        _, _, effective = intuitionistic_degrees(memberships, alpha=self.ifcm_alpha, beta=self.ifcm_beta)
        labels = np.argmax(effective, axis=1)
        objective = intuitionistic_objective(X, pso_centers, memberships, m=self.m,
                                              alpha=self.ifcm_alpha, beta=self.ifcm_beta)
        centers = pso_centers
        local_convergence: list[float] = []
        final_objective = objective
        if self.refine and self.local_max_iter > 0:
            local_result = IntuitionisticFuzzyCMeans(
                n_clusters=self.n_clusters, m=self.m, alpha=self.ifcm_alpha,
                beta=self.ifcm_beta, max_iter=self.local_max_iter, tol=1e-5,
                random_state=self.random_state, init_centers=pso_centers,
            ).fit_predict(X)
            labels, centers, effective = local_result.labels, local_result.centers, local_result.memberships
            local_convergence = local_result.convergence
            final_objective = float(local_result.extra["final_objective"])

        self.labels_, self.centers_, self.memberships_ = labels, centers, effective
        self.history_ = history
        self.n_iter_ = len(history) - 1
        self.best_fitness_ = global_best_fitness
        self.initial_best_fitness_ = float(history[0]["best_fitness"])
        self.final_pso_objective_ = float(objective)
        self.final_objective_ = float(final_objective)
        self.early_stopped_ = early_stopped
        self.max_fitness_evaluations_ = max_fitness_evaluations
        self.local_convergence_ = local_convergence
        assert self.fitness_evaluations_ <= self.max_fitness_evaluations_
        return self

    def fit_predict(self, X: np.ndarray) -> ClusteringResult:
        self.fit(X)
        return ClusteringResult(
            labels=self.labels_, centers=self.centers_, memberships=self.memberships_,
            convergence=[row["best_fitness"] for row in self.history_], n_iter=self.n_iter_,
            extra={"m": self.m, "swarm_size": self.swarm_size,
                   "inertia_weight": self.inertia_weight,
                   "cognitive_coefficient": self.cognitive_coefficient,
                   "social_coefficient": self.social_coefficient,
                   "max_iterations": self.max_iterations,
                   "convergence_tolerance": self.convergence_tolerance,
                   "best_fitness": self.best_fitness_,
                   "initial_best_fitness": self.initial_best_fitness_,
                   "final_pso_objective": self.final_pso_objective_,
                   "final_objective": self.final_objective_,
                   "objective_type": "intuitionistic_objective",
                   "pso_convergence_history": self.history_,
                   "early_stopped": self.early_stopped_,
                   "iterations_used": self.n_iter_,
                   "fitness_evaluations": self.fitness_evaluations_,
                   "max_fitness_evaluations": self.max_fitness_evaluations_,
                   "force_full_budget": self.force_full_budget,
                   "refine": self.refine,
                   "local_ifcm_iterations": len(self.local_convergence_)},
        )

    def _initialize_swarm(self, X, rng, lower, upper):
        n_samples, n_features = X.shape
        swarm = np.empty((self.swarm_size, self.n_clusters * n_features))
        feature_scale = np.maximum(X.std(axis=0), 1e-6)
        for idx in range(self.swarm_size):
            rows = rng.choice(n_samples, size=self.n_clusters, replace=n_samples < self.n_clusters)
            centers = X[rows].copy() + rng.normal(0.0, 0.05, size=(self.n_clusters, n_features)) * feature_scale
            swarm[idx] = np.clip(centers.ravel(), lower, upper)
        return swarm

    def _fitness(self, X, vector):
        self.fitness_evaluations_ += 1
        centers = vector.reshape(self.n_clusters, X.shape[1])
        memberships = memberships_from_centers(X, centers, self.m)
        return intuitionistic_objective(X, centers, memberships, m=self.m,
                                        alpha=self.ifcm_alpha, beta=self.ifcm_beta)
