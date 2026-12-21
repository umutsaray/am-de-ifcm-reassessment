"""Sensitivity of the success-rate rule to its window length w and growth factor c (reviewer-style check).

Runs AM-DE-IFCM (success-rate rule only, no trigger) for every (w, c) in the grid on all six datasets,
with the same budget (5000 evaluations), DE settings and seeds as the main study (first --n-seeds seeds
of src.config.SEEDS). For every setting it reports the mean pre-refinement objective J, ARI and accuracy,
and a paired Wilcoxon test of J against fixed-F DE-IFCM on the same seeds (Holm-corrected per dataset
over the grid).

Usage:
    python scripts/07_parameter_sensitivity.py [--n-seeds 10] [--workers 2] [--output results/parameter_sensitivity]
Requires data/processed/ (scripts 00 and 01). DE-IFCM reference values are taken from the archived runs.
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.config import DATASETS, SEEDS, DE_IFCM_PARAMS, IFCM_PARAMS
from src.data.prepare import load
from src.clustering.am_de_ifcm import AdaptiveMutationIFCM
from src.clustering.cluster_label_mapping import map_clusters_to_labels
from src.metrics.classification_metrics import compute_classification_metrics
from sklearn.metrics import adjusted_rand_score

WINDOWS = (3, 5, 10)
GROWTH = (1.1, 1.22, 1.5)


def run(task):
    dataset, w, c, seed = task
    X, y = load(dataset)
    model = AdaptiveMutationIFCM(
        n_clusters=len(np.unique(y)), variant="Base",
        m=DE_IFCM_PARAMS["fuzzification_factor"], population_size=DE_IFCM_PARAMS["population_size"],
        crossover_probability=DE_IFCM_PARAMS["crossover_probability"],
        mutation_scale=DE_IFCM_PARAMS["mutation_scale"], max_generations=DE_IFCM_PARAMS["max_generations"],
        convergence_tolerance=DE_IFCM_PARAMS["convergence_tolerance"], random_state=seed,
        ifcm_alpha=IFCM_PARAMS["alpha"], ifcm_beta=IFCM_PARAMS["beta"], refine=False,
        local_max_iter=IFCM_PARAMS["max_iter"], force_full_budget=DE_IFCM_PARAMS["force_full_budget"],
        window_size=w, c=c, f_min=0.1, f_max=0.9)
    result = model.fit_predict(X)
    labels, _ = map_clusters_to_labels(y, result.labels)
    win = model.window_history_
    return dict(dataset=dataset, window=w, c=c, seed=seed,
                J=result.extra.get("final_de_objective"),
                fitness_evaluations=result.extra.get("fitness_evaluations"),
                adjusted_rand=adjusted_rand_score(y, result.labels),
                accuracy=compute_classification_metrics(y, labels)["accuracy"],
                final_F=win[-1]["next_scale"] if win else np.nan,
                mean_F=float(np.mean([r["next_scale"] for r in win])) if win else np.nan)


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); out = np.empty(len(p)); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i])); out[i] = running
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--output", type=Path, default=Path("results/parameter_sensitivity"))
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    seeds = list(SEEDS[:a.n_seeds])
    cp = a.output / "runs.csv"
    rows = pd.read_csv(cp, float_precision="round_trip").to_dict("records") if cp.exists() else []
    done = {(r["dataset"], r["window"], r["c"], r["seed"]) for r in rows}
    todo = [t for t in product(a.datasets, WINDOWS, GROWTH, seeds) if t not in done]
    print(f"{len(todo)} runs to do", flush=True)
    with ProcessPoolExecutor(a.workers) as pool:
        for i in range(0, len(todo), 2 * a.workers):
            rows.extend(pool.map(run, todo[i:i + 2 * a.workers]))
            pd.DataFrame(rows).to_csv(cp.with_suffix(".tmp"), index=False)
            cp.with_suffix(".tmp").replace(cp)
            print(f"{len(rows)} runs written", flush=True)
    runs = pd.DataFrame(rows)
    # fixed-F DE-IFCM reference on the same seeds (archived)
    arch = pd.concat([pd.read_csv("results/runs_all.csv"), pd.read_csv("results/reference_baselines.csv")])
    de = arch[arch.algorithm == "DE-IFCM"].copy()
    de["J"] = de.final_de_objective.fillna(de.final_objective) if "final_de_objective" in de else de.final_objective
    de = de.set_index(["dataset", "seed"]).J
    out = []
    for d in runs.dataset.unique():
        block = []
        for (w, c), g in runs[runs.dataset == d].groupby(["window", "c"]):
            g = g.sort_values("seed")
            ref = de.loc[[(d, s) for s in g.seed]].to_numpy()
            diff = g.J.to_numpy() - ref
            p = wilcoxon(diff, zero_method="wilcox", method="approx").pvalue if np.any(diff != 0) else 1.0
            block.append(dict(dataset=d, window=w, c=c, n=len(g), J_mean=g.J.mean(), J_sd=g.J.std(),
                              DE_J_mean=ref.mean(), wins_vs_DE=int((diff < 0).sum()),
                              ARI_mean=g.adjusted_rand.mean(), accuracy_mean=g.accuracy.mean(),
                              mean_F=g.mean_F.mean(), p_raw=p))
        b = pd.DataFrame(block); b["p_holm"] = holm(b.p_raw); out.append(b)
    summary = pd.concat(out, ignore_index=True)
    summary.to_csv(a.output / "summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
