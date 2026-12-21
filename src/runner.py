import numpy as np
from src.config import AM_VARIANTS, DE_IFCM_PARAMS, PSO_IFCM_PARAMS, IFCM_PARAMS, FCM_PARAMS
from src.clustering.am_de_ifcm import AdaptiveMutationIFCM
from src.clustering.de_ifcm import DifferentialEvolutionIFCM
from src.clustering.fcm import FuzzyCMeans
from src.clustering.ifcm import IntuitionisticFuzzyCMeans
from src.clustering.kmeans_baseline import run_kmeans
from src.clustering.pso_ifcm import ParticleSwarmIFCM

def run_algorithm(algorithm_name: str, X: np.ndarray, n_clusters: int, seed: int):
    if algorithm_name == "K-Means":
        return run_kmeans(X, n_clusters=n_clusters, random_state=seed)
    if algorithm_name == "FCM":
        return FuzzyCMeans(
            n_clusters=n_clusters,
            m=FCM_PARAMS["fuzzification_factor"],
            max_iter=FCM_PARAMS["max_iter"],
            tol=FCM_PARAMS["tol"],
            random_state=seed,
        ).fit_predict(X)
    if algorithm_name == "IFCM":
        return IntuitionisticFuzzyCMeans(
            n_clusters=n_clusters,
            m=IFCM_PARAMS["fuzzification_factor"],
            alpha=IFCM_PARAMS["alpha"],
            beta=IFCM_PARAMS["beta"],
            max_iter=IFCM_PARAMS["max_iter"],
            tol=IFCM_PARAMS["tol"],
            random_state=seed,
        ).fit_predict(X)
    if algorithm_name == "DE-IFCM":
        return DifferentialEvolutionIFCM(
            n_clusters=n_clusters,
            m=DE_IFCM_PARAMS["fuzzification_factor"],
            population_size=DE_IFCM_PARAMS["population_size"],
            crossover_probability=DE_IFCM_PARAMS["crossover_probability"],
            mutation_scale=DE_IFCM_PARAMS["mutation_scale"],
            max_generations=DE_IFCM_PARAMS["max_generations"],
            convergence_tolerance=DE_IFCM_PARAMS["convergence_tolerance"],
            random_state=seed,
            ifcm_alpha=IFCM_PARAMS["alpha"],
            ifcm_beta=IFCM_PARAMS["beta"],
            refine=False,
            local_max_iter=0,
            force_full_budget=DE_IFCM_PARAMS["force_full_budget"],
        ).fit_predict(X)
    if algorithm_name == "DE-IFCM-Refined":
        return DifferentialEvolutionIFCM(
            n_clusters=n_clusters,
            m=DE_IFCM_PARAMS["fuzzification_factor"],
            population_size=DE_IFCM_PARAMS["population_size"],
            crossover_probability=DE_IFCM_PARAMS["crossover_probability"],
            mutation_scale=DE_IFCM_PARAMS["mutation_scale"],
            max_generations=DE_IFCM_PARAMS["max_generations"],
            convergence_tolerance=DE_IFCM_PARAMS["convergence_tolerance"],
            random_state=seed,
            ifcm_alpha=IFCM_PARAMS["alpha"],
            ifcm_beta=IFCM_PARAMS["beta"],
            refine=True,
            force_full_budget=DE_IFCM_PARAMS["force_full_budget"],
        ).fit_predict(X)
    if algorithm_name in {"PSO-IFCM", "PSO-IFCM-Refined"}:
        return ParticleSwarmIFCM(
            n_clusters=n_clusters,
            m=PSO_IFCM_PARAMS["fuzzification_factor"],
            swarm_size=PSO_IFCM_PARAMS["swarm_size"],
            inertia_weight=PSO_IFCM_PARAMS["inertia_weight"],
            cognitive_coefficient=PSO_IFCM_PARAMS["cognitive_coefficient"],
            social_coefficient=PSO_IFCM_PARAMS["social_coefficient"],
            max_iterations=PSO_IFCM_PARAMS["max_iterations"],
            convergence_tolerance=PSO_IFCM_PARAMS["convergence_tolerance"],
            patience=PSO_IFCM_PARAMS["patience"],
            random_state=seed,
            ifcm_alpha=IFCM_PARAMS["alpha"],
            ifcm_beta=IFCM_PARAMS["beta"],
            refine=algorithm_name.endswith("Refined"),
            local_max_iter=IFCM_PARAMS["max_iter"],
            force_full_budget=PSO_IFCM_PARAMS["force_full_budget"],
        ).fit_predict(X)
    if algorithm_name in AM_VARIANTS:
        model = AdaptiveMutationIFCM(
            n_clusters=n_clusters, variant=AM_VARIANTS[algorithm_name],
            m=DE_IFCM_PARAMS["fuzzification_factor"],
            population_size=DE_IFCM_PARAMS["population_size"],
            crossover_probability=DE_IFCM_PARAMS["crossover_probability"],
            mutation_scale=DE_IFCM_PARAMS["mutation_scale"],
            max_generations=DE_IFCM_PARAMS["max_generations"],
            convergence_tolerance=DE_IFCM_PARAMS["convergence_tolerance"],
            random_state=seed, ifcm_alpha=IFCM_PARAMS["alpha"], ifcm_beta=IFCM_PARAMS["beta"],
            refine=algorithm_name.endswith("-Refined"), local_max_iter=IFCM_PARAMS["max_iter"],
            force_full_budget=DE_IFCM_PARAMS["force_full_budget"],
            window_size=5, c=1.22, f_min=0.1, f_max=0.9,
        )
        result = model.fit_predict(X)
        windows = model.window_history_
        result.extra.update(window_history=windows,
                            final_F=windows[-1]["next_scale"] if windows else model.mutation_scale,
                            n_overrides=sum(row["override"] for row in windows))
        return result
    raise ValueError(f"Unknown algorithm: {algorithm_name}")


