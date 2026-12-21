"""jSO and success-rate L-SHADE applied to the IFCM centre-encoding problem (equal-budget comparators).

Encoding, bounds, initial population, objective and the 5,000-evaluation budget (including initialisation)
are identical to DE-IFCM, AM-DE-IFCM and SHADEIFCM. Both variants use linear population size reduction
from Np = 50 to 4 (the published initial sizes, e.g. 25 ln(D) sqrt(D) for jSO, exceed the budget for the
encoded dimensions here), an external archive limited to the current population size, and midpoint
bound repair.

``mode="jso"`` -- jSO (Brest, Maucec and Boskovic, CEC 2017):
  * memory size H = 5, initial M_F = 0.3, M_CR = 0.8; the last memory slot is fixed at F = CR = 0.9;
  * current-to-pBest-w/1: v = x + Fw (x_pbest - x) + F (x_r1 - x_r2), with Fw = 0.7F, 0.8F, 1.2F for
    nfes < 0.2, < 0.4, >= 0.4 of the budget;
  * p decreases linearly from 0.25 to 0.125;
  * CR = max(CR, 0.7) for nfes < 0.25 and max(CR, 0.6) for nfes < 0.5 of the budget; F <= 0.7 for
    nfes < 0.6 of the budget;
  * memory update as in iL-SHADE: the new entry is the mean of the old entry and the weighted Lehmer mean
    of the successful values (for both F and CR); a CR memory entry is set to the terminal value -1
    (giving CR = 0) when all successful CR values are 0.

``mode="lshade_sr"`` -- L-SHADE with success-rate-based scale factor (Stanovov and Semenkin, Mathematics
2024, 12, 516): F ~ Cauchy(SR^(1/c), 0.1) with SR = N_success / N of the previous generation and c = 4
(0.5 is used as the location in the first generation); CR keeps the L-SHADE success-history memory
(H = 6, p = 0.11).
"""
from __future__ import annotations

import numpy as np

from src.clustering.de_ifcm import DifferentialEvolutionIFCM
from src.clustering.fcm import ClusteringResult, memberships_from_centers
from src.clustering.ifcm import intuitionistic_degrees, intuitionistic_objective


def _lehmer(values, weights):
    values = np.asarray(values)
    return float(np.sum(weights * values ** 2) / np.sum(weights * values)) if np.sum(weights * values) > 0 else 0.0


class JSOIFCM(DifferentialEvolutionIFCM):
    def __init__(self, *args, mode: str = "jso", sr_root: float = 4.0, **kwargs):
        super().__init__(*args, **kwargs)
        if mode not in ("jso", "lshade_sr"):
            raise ValueError("mode must be 'jso' or 'lshade_sr'")
        self.mode = mode
        self.sr_root = sr_root

    def _score(self, X, vector):
        self.fitness_evaluations_ += 1
        centers = vector.reshape(self.n_clusters, X.shape[1])
        memberships = memberships_from_centers(X, centers, self.m)
        return intuitionistic_objective(X, centers, memberships, m=self.m,
                                        alpha=self.ifcm_alpha, beta=self.ifcm_beta)

    def fit(self, X: np.ndarray) -> "JSOIFCM":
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
        jso = self.mode == "jso"
        H = 5 if jso else 6
        MF = np.full(H, 0.3 if jso else 0.5)
        MCR = np.full(H, 0.8 if jso else 0.5)
        if jso:
            MF[-1] = MCR[-1] = 0.9
        n_free = H - 1 if jso else H
        k_mem = 0
        archive = np.empty((0, D))
        history = [float(fitness.min())]
        success_rate = None
        self.F_history_ = []

        while self.fitness_evaluations_ < budget:
            NP = len(population)
            frac = self.fitness_evaluations_ / budget
            order = np.argsort(fitness)
            new_pop, new_fit = population.copy(), fitness.copy()
            SF, SCR, dF, Fs = [], [], [], []
            for i in range(NP):
                if self.fitness_evaluations_ >= budget:
                    break
                frac = self.fitness_evaluations_ / budget
                r = rng.integers(H)
                CR = 0.0 if MCR[r] < 0 else float(np.clip(rng.normal(MCR[r], 0.1), 0.0, 1.0))
                loc = MF[r] if jso else (0.5 if success_rate is None else success_rate ** (1.0 / self.sr_root))
                F = 0.0
                while F <= 0.0:
                    F = loc + 0.1 * np.tan(np.pi * (rng.random() - 0.5))
                F = min(F, 1.0)
                if jso:
                    if frac < 0.25:
                        CR = max(CR, 0.7)
                    elif frac < 0.5:
                        CR = max(CR, 0.6)
                    if frac < 0.6:
                        F = min(F, 0.7)
                    Fw = F * (0.7 if frac < 0.2 else 0.8 if frac < 0.4 else 1.2)
                    p = 0.25 - 0.125 * frac
                else:
                    Fw = F
                    p = 0.11
                Fs.append(F)
                n_best = max(2, int(round(p * NP)))
                pbest = population[order[rng.integers(n_best)]]
                r1 = rng.choice([j for j in range(NP) if j != i])
                pool = np.vstack([population, archive]) if len(archive) else population
                r2 = rng.choice([j for j in range(len(pool)) if j != i and j != r1])
                x = population[i]
                v = x + Fw * (pbest - x) + F * (population[r1] - pool[r2])
                lo, hi = v < lower, v > upper
                v[lo] = (lower[lo] + x[lo]) / 2
                v[hi] = (upper[hi] + x[hi]) / 2
                mask = rng.random(D) < CR
                mask[rng.integers(D)] = True
                u = np.where(mask, v, x)
                fu = self._score(X, u)
                if fu <= fitness[i]:
                    if fu < fitness[i]:
                        archive = np.vstack([archive, x[None, :]])
                        SF.append(F); SCR.append(CR); dF.append(fitness[i] - fu)
                    new_pop[i], new_fit[i] = u, fu
            evaluated = len(Fs)
            population, fitness = new_pop, new_fit
            self.F_history_.append(float(np.mean(Fs)) if Fs else np.nan)
            success_rate = len(SF) / evaluated if evaluated else success_rate
            if SF:
                w = np.asarray(dF) / np.sum(dF)
                if jso:
                    MF[k_mem] = (_lehmer(SF, w) + MF[k_mem]) / 2
                    MCR[k_mem] = -1.0 if max(SCR) == 0 else (_lehmer(SCR, w) + max(MCR[k_mem], 0.0)) / 2
                else:
                    MF[k_mem] = _lehmer(SF, w)
                    MCR[k_mem] = float(np.sum(w * np.asarray(SCR)))
                k_mem = (k_mem + 1) % n_free
            target = max(4, int(round(NP0 + (4 - NP0) * self.fitness_evaluations_ / budget)))
            if target < len(population):
                keep = np.argsort(fitness)[:target]
                population, fitness = population[keep], fitness[keep]
            if len(archive) > len(population):
                archive = archive[rng.choice(len(archive), len(population), replace=False)]
            history.append(float(fitness.min()))

        best = population[int(np.argmin(fitness))]
        centers = best.reshape(self.n_clusters, p_dim)
        memb = memberships_from_centers(X, centers, self.m)
        _, _, eff = intuitionistic_degrees(memb, alpha=self.ifcm_alpha, beta=self.ifcm_beta)
        self.labels_ = np.argmax(eff, axis=1)
        self.centers_ = centers
        self.memberships_ = eff
        self.final_de_objective_ = float(intuitionistic_objective(X, centers, memb, m=self.m,
                                                                  alpha=self.ifcm_alpha, beta=self.ifcm_beta))
        self.de_convergence_ = history
        self.n_iter_ = len(history) - 1
        self.final_memory_F_ = float(np.mean(MF)) if jso else (success_rate or np.nan)
        assert self.fitness_evaluations_ <= budget
        return self

    def fit_predict(self, X: np.ndarray) -> ClusteringResult:
        self.fit(X)
        return ClusteringResult(labels=self.labels_, centers=self.centers_, memberships=self.memberships_,
                                convergence=self.de_convergence_, n_iter=self.n_iter_,
                                extra=dict(final_de_objective=self.final_de_objective_,
                                           final_objective=self.final_de_objective_,
                                           fitness_evaluations=self.fitness_evaluations_,
                                           final_F=self.final_memory_F_))
