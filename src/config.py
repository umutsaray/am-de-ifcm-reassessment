"""Study registry in manuscript nomenclature."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42,7,21,100,2026,1,2,3,4,5,10,11,12,13,14,15,16,17,18,19,20,25,30,35,40,50,60,70,80,90)
DATASETS = ("Breast Cancer Wisconsin","Chronic Kidney Disease (corrected)","Parkinsons","Heart Disease (Cleveland)","New-Thyroid","Dermatology")
ORIGINAL = ("K-Means","FCM","IFCM","DE-IFCM","DE-IFCM-Refined","PSO-IFCM","PSO-IFCM-Refined")
AM_VARIANTS = {"AM-DE-IFCM":"Base","AM-DE-IFCM+D":"Diversity","AM-DE-IFCM+H":"Hesitation","AM-DE-IFCM+D-Refined":"Diversity"}
CONFIGS = ORIGINAL + tuple(AM_VARIANTS)

DE_IFCM_PARAMS = {
    "population_size": 50,
    "crossover_probability": 0.9,
    "mutation_scale": 0.1,
    "max_generations": 100,
    "convergence_tolerance": 0.001,
    "fuzzification_factor": 2.0,
    "random_seed": 42,
    "force_full_budget": True,
}

PSO_IFCM_PARAMS = {
    "swarm_size": 50,
    "inertia_weight": 0.7,
    "cognitive_coefficient": 1.5,
    "social_coefficient": 1.5,
    "max_iterations": 100,
    "convergence_tolerance": 0.001,
    "patience": 5,
    "fuzzification_factor": 2.0,
    "force_full_budget": True,
}

FCM_PARAMS = {
    "fuzzification_factor": 2.0,
    "max_iter": 300,
    "tol": 1e-5,
}

IFCM_PARAMS = {
    "fuzzification_factor": 2.0,
    "alpha": 0.5,
    "beta": 0.5,
    "max_iter": 300,
    "tol": 1e-5,
}


