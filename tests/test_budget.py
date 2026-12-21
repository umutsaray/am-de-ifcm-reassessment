import pandas as pd

def test_all_optimizer_budgets():
    runs=pd.concat([pd.read_csv("results/"+f) for f in ("runs_all.csv","reference_baselines.csv")])
    opts=runs[~runs.algorithm.isin(["K-Means","IFCM","FCM"])]
    assert len(opts)==1440 and opts.fitness_evaluations.eq(5000).all()


def test_shade_budget_and_archive():
    runs = pd.read_csv("results/shade/runs.csv")
    assert len(runs) == 1440 and runs.fitness_evaluations.eq(5000).all()


def test_shade_runs_exact_budget():
    import numpy as np
    from src.clustering.shade_ifcm import SHADEIFCM
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3))
    for lpsr in (False, True):
        m = SHADEIFCM(n_clusters=2, population_size=10, max_generations=20, random_state=1,
                      force_full_budget=True, lpsr=lpsr).fit(X)
        assert m.fitness_evaluations_ == 200


def test_jso_and_sr_budget():
    import numpy as np
    from src.clustering.jso_ifcm import JSOIFCM
    X = np.random.default_rng(0).normal(size=(60, 3))
    for mode in ("jso", "lshade_sr"):
        m = JSOIFCM(n_clusters=2, population_size=10, max_generations=20, random_state=1,
                    force_full_budget=True, mode=mode).fit(X)
        assert m.fitness_evaluations_ == 200
