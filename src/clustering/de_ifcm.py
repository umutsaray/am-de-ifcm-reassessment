from __future__ import annotations

import numpy as np

from src.clustering.fcm import ClusteringResult, memberships_from_centers
from src.clustering.ifcm import IntuitionisticFuzzyCMeans, intuitionistic_degrees, intuitionistic_objective


class DifferentialEvolutionIFCM:
    def __init__(
        self,
        n_clusters: int,
        m: float = 2.0,
        population_size: int = 50,
        crossover_probability: float = 0.9,
        mutation_scale: float = 0.1,
        max_generations: int = 100,
        convergence_tolerance: float = 0.001,
        random_state: int = 42,
        ifcm_alpha: float = 0.5,
        ifcm_beta: float = 0.5,
        refine: bool = False,
        local_max_iter: int = 300,
        force_full_budget: bool = False,
    ) -> None:
        self.n_clusters = n_clusters
        self.m = m
        self.population_size = population_size
        self.crossover_probability = crossover_probability
        self.mutation_scale = mutation_scale
        self.max_generations = max_generations
        self.convergence_tolerance = convergence_tolerance
        self.random_state = random_state
        self.ifcm_alpha = ifcm_alpha
        self.ifcm_beta = ifcm_beta
        self.refine = refine
        self.local_max_iter = local_max_iter
        self.force_full_budget = force_full_budget

    def fit(self, X: np.ndarray) -> "DifferentialEvolutionIFCM":
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.random_state)
        n_features = X.shape[1]
        vector_size = self.n_clusters * n_features

        lower = np.tile(X.min(axis=0), self.n_clusters)
        upper = np.tile(X.max(axis=0), self.n_clusters)
        equal_bounds = upper <= lower
        upper[equal_bounds] = lower[equal_bounds] + 1e-6

        population = self._initialize_population(X, rng, lower, upper)
        self.fitness_evaluations_ = 0
        fitness = np.array([self._fitness(X, individual) for individual in population])
        best_index = int(np.argmin(fitness))
        best_vector = population[best_index].copy()
        best_fitness = float(fitness[best_index])
        convergence_history = [
            {
                "generation": 0,
                "best_fitness": best_fitness,
                "mean_population_fitness": float(np.mean(fitness)),
                "std_population_fitness": float(np.std(fitness, ddof=0)),
            }
        ]

        stagnant_generations = 0
        early_stopped = False
        max_fitness_evaluations = self.population_size * self.max_generations
        # The initial population is the first population-sized evaluation batch.
        # This makes the advertised 50 x 100 budget exactly 5,000 calls, rather
        # than 5,050 calls from adding initialization on top of 100 generations.
        for generation in range(1, self.max_generations):
            previous_best = best_fitness
            for idx in range(self.population_size):
                donor_indices = rng.choice(
                    [candidate for candidate in range(self.population_size) if candidate != idx],
                    size=3,
                    replace=False,
                )
                a, b, c = population[donor_indices]
                mutant = np.clip(a + self.mutation_scale * (b - c), lower, upper)
                crossover_mask = rng.random(vector_size) < self.crossover_probability
                crossover_mask[rng.integers(0, vector_size)] = True
                trial = np.where(crossover_mask, mutant, population[idx])
                trial_fitness = self._fitness(X, trial)
                if trial_fitness < fitness[idx]:
                    population[idx] = trial
                    fitness[idx] = trial_fitness
                    if trial_fitness < best_fitness:
                        best_fitness = float(trial_fitness)
                        best_vector = trial.copy()

            convergence_history.append(
                {
                    "generation": generation,
                    "best_fitness": best_fitness,
                    "mean_population_fitness": float(np.mean(fitness)),
                    "std_population_fitness": float(np.std(fitness, ddof=0)),
                }
            )
            if abs(previous_best - best_fitness) <= self.convergence_tolerance:
                stagnant_generations += 1
            else:
                stagnant_generations = 0
            if not self.force_full_budget and generation >= 5 and stagnant_generations >= 5:
                early_stopped = True
                break

        de_centers = best_vector.reshape(self.n_clusters, n_features)
        de_memberships = memberships_from_centers(X, de_centers, self.m)
        _, de_hesitation, de_effective_memberships = intuitionistic_degrees(
            de_memberships,
            alpha=self.ifcm_alpha,
            beta=self.ifcm_beta,
        )
        de_labels = np.argmax(de_effective_memberships, axis=1)
        de_objective = intuitionistic_objective(
            X,
            de_centers,
            de_memberships,
            m=self.m,
            alpha=self.ifcm_alpha,
            beta=self.ifcm_beta,
        )

        local_convergence: list[float] = []
        refinement_objective = de_objective
        if self.refine and self.local_max_iter > 0:
            local_model = IntuitionisticFuzzyCMeans(
                n_clusters=self.n_clusters,
                m=self.m,
                alpha=self.ifcm_alpha,
                beta=self.ifcm_beta,
                max_iter=self.local_max_iter,
                tol=1e-5,
                random_state=self.random_state,
                init_centers=de_centers,
            )
            local_result = local_model.fit_predict(X)
            labels = local_result.labels
            centers = local_result.centers
            memberships = local_result.memberships
            local_convergence = local_result.convergence
            refinement_objective = float(local_result.extra["final_objective"])
        else:
            labels = de_labels
            centers = de_centers
            memberships = de_effective_memberships

        self.labels_ = labels
        self.centers_ = centers
        self.memberships_ = memberships
        self.de_centers_ = de_centers
        self.de_memberships_ = de_effective_memberships
        self.de_labels_ = de_labels
        self.de_convergence_ = [row["best_fitness"] for row in convergence_history]
        self.de_convergence_history_ = convergence_history
        self.local_convergence_ = local_convergence
        self.n_iter_ = len(convergence_history) - 1
        self.best_fitness_ = best_fitness
        self.initial_best_fitness_ = float(convergence_history[0]["best_fitness"])
        self.final_de_objective_ = float(de_objective)
        self.final_objective_ = float(refinement_objective)
        self.early_stopped_ = early_stopped
        self.generations_used_ = len(convergence_history) - 1
        self.max_fitness_evaluations_ = max_fitness_evaluations
        assert self.fitness_evaluations_ <= self.max_fitness_evaluations_
        return self

    def fit_predict(self, X: np.ndarray) -> ClusteringResult:
        self.fit(X)
        return ClusteringResult(
            labels=self.labels_,
            centers=self.centers_,
            memberships=self.memberships_,
            convergence=self.de_convergence_,
            n_iter=self.n_iter_,
            extra={
                "m": self.m,
                "population_size": self.population_size,
                "crossover_probability": self.crossover_probability,
                "mutation_scale": self.mutation_scale,
                "max_generations": self.max_generations,
                "convergence_tolerance": self.convergence_tolerance,
                "best_fitness": self.best_fitness_,
                "initial_best_fitness": self.initial_best_fitness_,
                "final_de_objective": self.final_de_objective_,
                "final_objective": self.final_objective_,
                "objective_type": "intuitionistic_objective",
                "de_convergence_history": self.de_convergence_history_,
                "early_stopped": self.early_stopped_,
                "generations_used": self.generations_used_,
                "de_centers_before_refinement": self.de_centers_,
                "centers_after_refinement": self.centers_,
                "refine": self.refine,
                "local_ifcm_iterations": len(self.local_convergence_),
                "fitness_evaluations": self.fitness_evaluations_,
                "max_fitness_evaluations": self.max_fitness_evaluations_,
                "force_full_budget": self.force_full_budget,
            },
        )

    def _initialize_population(
        self,
        X: np.ndarray,
        rng: np.random.Generator,
        lower: np.ndarray,
        upper: np.ndarray,
    ) -> np.ndarray:
        n_samples, n_features = X.shape
        population = np.empty((self.population_size, self.n_clusters * n_features), dtype=float)
        feature_scale = np.maximum(X.std(axis=0), 1e-6)
        for idx in range(self.population_size):
            row_indices = rng.choice(n_samples, size=self.n_clusters, replace=n_samples < self.n_clusters)
            centers = X[row_indices].copy()
            centers += rng.normal(0.0, 0.05, size=centers.shape) * feature_scale
            population[idx] = np.clip(centers.ravel(), lower, upper)
        return population

    def _fitness(self, X: np.ndarray, vector: np.ndarray) -> float:
        self.fitness_evaluations_ += 1
        centers = vector.reshape(self.n_clusters, X.shape[1])
        memberships = memberships_from_centers(X, centers, self.m)
        return intuitionistic_objective(
            X,
            centers,
            memberships,
            m=self.m,
            alpha=self.ifcm_alpha,
            beta=self.ifcm_beta,
        )
