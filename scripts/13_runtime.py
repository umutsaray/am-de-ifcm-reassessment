"""Wall-clock cost per run (reviewer-style check).

Times each configuration on every dataset for the first --n-seeds seeds, in a single process
(one thread for BLAS is recommended: OMP_NUM_THREADS=1). Reports median seconds per run, objective
evaluations (metaheuristics) or iterations (FCM/IFCM). Absolute times depend on hardware; the ratios
between configurations are the quantity of interest.

Usage:
    OMP_NUM_THREADS=1 python scripts/13_runtime.py [--n-seeds 5] [--output results/runtime]
"""
import argparse
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from src.config import DATASETS, SEEDS, DE_IFCM_PARAMS, IFCM_PARAMS
from src.clustering.shade_ifcm import SHADEIFCM
from src.data.prepare import load
from src.runner import run_algorithm

CONFIGS = ("K-Means", "FCM", "IFCM", "DE-IFCM", "PSO-IFCM", "AM-DE-IFCM", "AM-DE-IFCM+D-Refined",
           "SHADE-IFCM", "L-SHADE-IFCM")


def run(alg, X, k, seed):
    if "SHADE" in alg:
        m = SHADEIFCM(n_clusters=k, population_size=DE_IFCM_PARAMS["population_size"],
                      max_generations=DE_IFCM_PARAMS["max_generations"], random_state=seed,
                      ifcm_alpha=IFCM_PARAMS["alpha"], ifcm_beta=IFCM_PARAMS["beta"],
                      force_full_budget=True, lpsr=alg.startswith("L-"))
        r = m.fit_predict(X)
        return r.extra["fitness_evaluations"], np.nan
    r = run_algorithm(alg, X, k, seed)
    return r.extra.get("fitness_evaluations", np.nan), (r.n_iter if alg in ("FCM", "IFCM") else np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--output", type=Path, default=Path("results/runtime"))
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in DATASETS:
        X, y = load(d)
        k = len(np.unique(y))
        for alg in CONFIGS:
            for s in SEEDS[:a.n_seeds]:
                t = time.perf_counter()
                ev, it = run(alg, X, k, s)
                rows.append(dict(dataset=d, algorithm=alg, seed=s, seconds=time.perf_counter() - t,
                                 evaluations=ev, iterations=it))
        print(pd.DataFrame(rows)[lambda t: t.dataset == d].groupby("algorithm").seconds.median().round(3).to_dict(),
              flush=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(a.output / "runs.csv", index=False)
    s = runs.groupby(["dataset", "algorithm"]).agg(median_seconds=("seconds", "median"),
                                                   iterations=("iterations", "median")).reset_index()
    s.to_csv(a.output / "summary.csv", index=False)
    (a.output / "machine.txt").write_text(f"{platform.platform()}\n{platform.processor()}\npython {platform.python_version()}\n")
    print(s.pivot(index="algorithm", columns="dataset", values="median_seconds").round(3).to_string())


if __name__ == "__main__":
    main()
