from __future__ import annotations

import numpy as np
from scipy.spatial.distance import pdist

from src.clustering.fcm import memberships_from_centers
from src.clustering.ifcm import IntuitionisticFuzzyCMeans, intuitionistic_degrees, intuitionistic_objective


from src.clustering.de_ifcm import DifferentialEvolutionIFCM


class AdaptiveMutationIFCM(DifferentialEvolutionIFCM):
    """Adaptive mutation with nonoverlapping windows of complete generations."""

    def __init__(self, *args, variant="Base", window_size: int = 5, c: float = 1.22,
                 f_min=0.1, f_max=0.9, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(window_size, int) or window_size < 1 or not np.isfinite(c) or c < 1:
            raise ValueError("Expected a positive integer window_size and finite c >= 1")
        if variant not in ("Base", "Hesitation", "Diversity"):
            raise ValueError("Unknown variant")
        if not 0 < f_min <= self.mutation_scale <= f_max:
            raise ValueError("Initial mutation scale outside requested bounds")
        self.variant = variant
        self.f_min, self.f_max = f_min, f_max
        self.window_size = window_size
        self.c = c

    def _trial_score(self, X, vector):
        self.fitness_evaluations_ += 1
        centers = vector.reshape(self.n_clusters, X.shape[1])
        memberships = memberships_from_centers(X, centers, self.m)
        score = intuitionistic_objective(X, centers, memberships, m=self.m,
                                        alpha=self.ifcm_alpha, beta=self.ifcm_beta)
        _, hesitation, _ = intuitionistic_degrees(memberships, alpha=self.ifcm_alpha,
                                                  beta=self.ifcm_beta)
        return score, float(hesitation.mean())

    def fit(self, X: np.ndarray) -> "AdaptiveMutationIFCM":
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
        fitness, survivor_h = np.array([self._trial_score(X, individual)
                                        for individual in population]).T.copy()
        initial_h = float(survivor_h.mean())
        initial_d = float(pdist(population).mean())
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

        scale = self.mutation_scale
        accepted = 0
        self.window_history_ = []
        self.trial_hesitation_ = []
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
                mutant = np.clip(a + scale * (b - c), lower, upper)
                crossover_mask = rng.random(vector_size) < self.crossover_probability
                crossover_mask[rng.integers(0, vector_size)] = True
                trial = np.where(crossover_mask, mutant, population[idx])
                trial_fitness, hesitation = self._trial_score(X, trial)
                self.trial_hesitation_.append(hesitation)
                if trial_fitness < fitness[idx]:
                    survivor_h[idx] = hesitation
                    accepted += 1
                    population[idx] = trial
                    fitness[idx] = trial_fitness
                    if trial_fitness < best_fitness:
                        best_fitness = float(trial_fitness)
                        best_vector = trial.copy()

            if generation % self.window_size == 0:
                rate = accepted / (self.population_size * self.window_size)
                proposed = scale
                if rate > 0.2:
                    proposed = min(scale * self.c, self.f_max)
                elif rate < 0.2:
                    proposed = max(scale / self.c, self.f_min)
                h = float(survivor_h.mean())
                d = float(pdist(population).mean())
                h_ratio = h / initial_h if initial_h else np.nan
                d_ratio = d / initial_d if initial_d else np.nan
                override = ((self.variant == "Hesitation" and h_ratio < 0.9)
                            or (self.variant == "Diversity" and d_ratio < 0.1))
                next_scale = self.f_max if override else proposed
                self.window_history_.append(dict(
                    generation=generation, successes=accepted, success_rate=rate,
                    scale=scale, rechenberg_scale=proposed, next_scale=next_scale,
                    initial_h=initial_h, h=h, h_ratio=h_ratio,
                    initial_d=initial_d, d=d, d_ratio=d_ratio, override=override))
                scale = next_scale
                accepted = 0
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

