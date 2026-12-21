"""SHADE (Tanabe and Fukunaga, 2013) applied to the IFCM centre-encoding problem.

Equal-budget comparator for AM-DE-IFCM. Encoding, bounds, initial population, objective (intuitionistic
objective of the decoded centres) and evaluation budget (Np x G = 5,000 calls including initialisation)
are identical to DE-IFCM and AM-DE-IFCM; only the search operator differs:

* mutation current-to-pbest/1 with an external archive (|A| <= Np);
* per-individual F ~ Cauchy(M_F[r], 0.1) truncated to (0, 1], CR ~ N(M_CR[r], 0.1) clipped to [0, 1];
* success-history memories of size H (H = Np, as in the original SHADE) updated with weighted Lehmer (F)
  and weighted arithmetic (CR) means;
* p drawn uniformly from [2/Np, 0.2] for each individual;
* out-of-bound components set to the midpoint between the parent and the violated bound.

A variant with linear population size reduction (L-SHADE, Tanabe and Fukunaga, 2014) is available with
``lpsr=True``; the population shrinks linearly from Np to 4 as the evaluation budget is consumed, and the
L-SHADE settings H = 6 and p = 0.11 are used.
"""
from __future__ import annotations

import numpy as np

from src.clustering.de_ifcm import DifferentialEvolutionIFCM
from src.clustering.fcm import ClusteringResult, memberships_from_centers
from src.clustering.ifcm import intuitionistic_degrees, intuitionistic_objective


class SHADEIFCM(DifferentialEvolutionIFCM):
    def __init__(self, *args, memory_size: int | None = None, lpsr: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.lpsr = lpsr
        self.memory_size = memory_size or (6 if lpsr else self.population_size)

    def _score(self, X, vector):
        self.fitness_evaluations_ += 1
        centers = vector.reshape(self.n_clusters, X.shape[1])
        memberships = memberships_from_centers(X, centers, self.m)
        return intuitionistic_objective(X, centers, memberships, m=self.m,
                                        alpha=self.ifcm_alpha, beta=self.ifcm_beta)

    def fit(self, X: np.ndarray) -> "SHADEIFCM":
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.random_state)
        p_dim = X.shape[1]
        D = self.n_clusters * p_dim
        lower = np.tile(X.min(axis=0), self.n_clusters)
        upper = np.tile(X.max(axis=0), self.n_clusters)
        eq = upper <= lower
        upper[eq] = lower[eq] + 1e-6

        NP0 = self.population_size
        budget = self.population_size * self.max_generations
        population = self._initialize_population(X, rng, lower, upper)
        self.fitness_evaluations_ = 0
        fitness = np.array([self._score(X, ind) for ind in population])
        H = self.memory_size
        MF, MCR = np.full(H, 0.5), np.full(H, 0.5)
        k_mem = 0
        archive = np.empty((0, D))
        history = [float(fitness.min())]
        self.F_history_ = []

        while self.fitness_evaluations_ < budget:
            NP = len(population)
            order = np.argsort(fitness)
            new_pop, new_fit = population.copy(), fitness.copy()
            SF, SCR, dF = [], [], []
            Fs = []
            for i in range(NP):
                if self.fitness_evaluations_ >= budget:
                    break
                r = rng.integers(H)
                CR = float(np.clip(rng.normal(MCR[r], 0.1), 0.0, 1.0))
                F = 0.0
                while F <= 0.0:
                    F = MF[r] + 0.1 * np.tan(np.pi * (rng.random() - 0.5))
                F = min(F, 1.0)
                Fs.append(F)
                p = 0.11 if self.lpsr else rng.uniform(2.0 / NP, 0.2)
                n_best = max(2, int(round(p * NP)))
                pbest = population[order[rng.integers(n_best)]]
                r1 = rng.choice([j for j in range(NP) if j != i])
                pool = np.vstack([population, archive]) if len(archive) else population
                cand = [j for j in range(len(pool)) if j != i and j != r1]
                r2 = rng.choice(cand)
                x = population[i]
                v = x + F * (pbest - x) + F * (population[r1] - pool[r2])
                low_viol, up_viol = v < lower, v > upper
                v[low_viol] = (lower[low_viol] + x[low_viol]) / 2
                v[up_viol] = (upper[up_viol] + x[up_viol]) / 2
                mask = rng.random(D) < CR
                mask[rng.integers(D)] = True
                u = np.where(mask, v, x)
                fu = self._score(X, u)
                if fu <= fitness[i]:
                    if fu < fitness[i]:
                        archive = np.vstack([archive, x[None, :]])
                        SF.append(F); SCR.append(CR); dF.append(fitness[i] - fu)
                    new_pop[i], new_fit[i] = u, fu
            population, fitness = new_pop, new_fit
            self.F_history_.append(float(np.mean(Fs)) if Fs else np.nan)
            if len(archive) > NP0:
                archive = archive[rng.choice(len(archive), NP0, replace=False)]
            if SF:
                w = np.asarray(dF) / np.sum(dF)
                SF, SCR = np.asarray(SF), np.asarray(SCR)
                MF[k_mem] = np.sum(w * SF ** 2) / np.sum(w * SF)
                MCR[k_mem] = np.sum(w * SCR)
                k_mem = (k_mem + 1) % H
            if self.lpsr:
                target = int(round(NP0 + (4 - NP0) * self.fitness_evaluations_ / budget))
                target = max(4, target)
                if target < len(population):
                    keep = np.argsort(fitness)[:target]
                    population, fitness = population[keep], fitness[keep]
                    if len(archive) > target:
                        archive = archive[rng.choice(len(archive), target, replace=False)]
            history.append(float(fitness.min()))

        best = population[int(np.argmin(fitness))]
        centers = best.reshape(self.n_clusters, p_dim)
        memb = memberships_from_centers(X, centers, self.m)
        _, hes, eff = intuitionistic_degrees(memb, alpha=self.ifcm_alpha, beta=self.ifcm_beta)
        self.labels_ = np.argmax(eff, axis=1)
        self.centers_ = centers
        self.memberships_ = eff
        self.final_de_objective_ = float(intuitionistic_objective(X, centers, memb, m=self.m,
                                                                  alpha=self.ifcm_alpha, beta=self.ifcm_beta))
        self.final_objective_ = self.final_de_objective_
        self.de_convergence_ = history
        self.n_iter_ = len(history) - 1
        self.final_memory_F_ = float(np.mean(MF))
        assert self.fitness_evaluations_ <= budget
        return self

    def fit_predict(self, X: np.ndarray) -> ClusteringResult:
        self.fit(X)
        return ClusteringResult(labels=self.labels_, centers=self.centers_, memberships=self.memberships_,
                                convergence=self.de_convergence_, n_iter=self.n_iter_,
                                extra=dict(final_de_objective=self.final_de_objective_,
                                           final_objective=self.final_objective_,
                                           fitness_evaluations=self.fitness_evaluations_,
                                           final_F=self.final_memory_F_))
