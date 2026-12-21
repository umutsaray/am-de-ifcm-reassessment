"""Equal-budget comparison with success-history and success-rate adaptive DE (reviewer-style check).

Four comparators use the same encoding, bounds, initial population, objective and 5,000-evaluation budget
as DE-IFCM and AM-DE-IFCM, on the same 30 seeds:
  SHADE-IFCM and L-SHADE-IFCM (src/clustering/shade_ifcm.py),
  jSO-IFCM and L-SHADE-SR-IFCM (L-SHADE with success-rate-based F; src/clustering/jso_ifcm.py).
For each run the pre-refinement objective J, ARI, NMI and accuracy (Hungarian mapping) are recorded, and
also those after IFCM refinement from the best centres (``-Refined``).
Paired two-sided Wilcoxon tests (16 per dataset, Holm-adjusted within each dataset) compare J with
AM-DE-IFCM, DE-IFCM and L-SHADE-IFCM and ARI with AM-DE-IFCM and plain IFCM (see tests.csv).

Usage:
    python scripts/11_shade_comparison.py [--workers 2] [--output results/shade]
           [--algorithms jSO-IFCM L-SHADE-SR-IFCM] [--stats-only]
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from src.config import DATASETS, SEEDS, DE_IFCM_PARAMS, IFCM_PARAMS
from src.clustering.cluster_label_mapping import map_clusters_to_labels
from src.clustering.ifcm import IntuitionisticFuzzyCMeans
from src.clustering.jso_ifcm import JSOIFCM
from src.clustering.shade_ifcm import SHADEIFCM
from src.data.prepare import load
from src.metrics.classification_metrics import compute_classification_metrics


VARIANTS = ("SHADE-IFCM", "L-SHADE-IFCM", "jSO-IFCM", "L-SHADE-SR-IFCM")


def run(task):
    dataset, variant, seed = task
    X, y = load(dataset)
    k = len(np.unique(y))
    t0 = time.perf_counter()
    common = dict(n_clusters=k, m=2.0, population_size=DE_IFCM_PARAMS["population_size"],
                  crossover_probability=DE_IFCM_PARAMS["crossover_probability"],
                  mutation_scale=DE_IFCM_PARAMS["mutation_scale"],
                  max_generations=DE_IFCM_PARAMS["max_generations"], random_state=seed,
                  ifcm_alpha=IFCM_PARAMS["alpha"], ifcm_beta=IFCM_PARAMS["beta"], force_full_budget=True)
    if variant in ("SHADE-IFCM", "L-SHADE-IFCM"):
        model = SHADEIFCM(**common, lpsr=(variant == "L-SHADE-IFCM"))
    else:
        model = JSOIFCM(**common, mode={"jSO-IFCM": "jso", "L-SHADE-SR-IFCM": "lshade_sr"}[variant])
    r = model.fit_predict(X)
    secs = time.perf_counter() - t0
    rows = []
    mapped, _ = map_clusters_to_labels(y, r.labels)
    rows.append(dict(dataset=dataset, algorithm=variant, seed=seed, J=r.extra["final_de_objective"],
                     fitness_evaluations=r.extra["fitness_evaluations"], seconds=secs,
                     occupied=len(np.unique(r.labels)), adjusted_rand=adjusted_rand_score(y, r.labels),
                     nmi=normalized_mutual_info_score(y, r.labels),
                     accuracy=compute_classification_metrics(y, mapped)["accuracy"], final_F_memory=r.extra["final_F"]))
    ref = IntuitionisticFuzzyCMeans(n_clusters=k, m=2.0, alpha=IFCM_PARAMS["alpha"], beta=IFCM_PARAMS["beta"],
                                    max_iter=IFCM_PARAMS["max_iter"], tol=1e-5, random_state=seed,
                                    init_centers=model.centers_).fit_predict(X)
    mapped, _ = map_clusters_to_labels(y, ref.labels)
    rows.append(dict(dataset=dataset, algorithm=variant + "-Refined", seed=seed, J=ref.extra["final_objective"],
                     fitness_evaluations=r.extra["fitness_evaluations"], seconds=time.perf_counter() - t0,
                     occupied=len(np.unique(ref.labels)), adjusted_rand=adjusted_rand_score(y, ref.labels),
                     nmi=normalized_mutual_info_score(y, ref.labels),
                     accuracy=compute_classification_metrics(y, mapped)["accuracy"]))
    return rows


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); out = np.empty(len(p)); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i])); out[i] = running
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--output", type=Path, default=Path("results/shade"))
    ap.add_argument("--stats-only", action="store_true")
    ap.add_argument("--algorithms", nargs="+", default=list(VARIANTS), choices=list(VARIANTS),
                    help="variants to run; rows for other variants already in runs.csv are kept")
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(a.output / "runs.csv", float_precision="round_trip") if (a.output / "runs.csv").exists() else pd.DataFrame()
    if a.stats_only:
        runs = old
    else:
        tasks = list(product(DATASETS, a.algorithms, SEEDS))
        out = []
        with ProcessPoolExecutor(a.workers) as ex:
            for i, rows in enumerate(ex.map(run, tasks, chunksize=2)):
                out += rows
                if i % 30 == 0:
                    print(i, rows[0], flush=True)
        runs = pd.DataFrame(out)
        if len(old):
            keep = ~old.algorithm.str.replace("-Refined", "", regex=False).isin(a.algorithms)
            runs = pd.concat([old[keep], runs], ignore_index=True)
        runs.to_csv(a.output / "runs.csv", index=False)

    # Archived comparators: AM variants in runs_all.csv; the seven original configurations in
    # reference_baselines.csv. J is the pre-refinement objective for metaheuristics.
    arch = pd.read_csv("results/runs_all.csv")
    arch = arch.assign(J=arch.final_de_objective.fillna(arch.final_pso_objective).fillna(arch.final_objective))
    base = pd.read_csv("results/reference_baselines.csv").assign(J=lambda t: t.final_objective)
    arch = pd.concat([arch[["dataset", "algorithm", "seed", "J", "adjusted_rand", "accuracy"]],
                      base[["dataset", "algorithm", "seed", "J", "adjusted_rand", "accuracy"]]])
    arch = arch.drop_duplicates(["dataset", "algorithm", "seed"])
    summ, tests = [], []
    for d in DATASETS:
        for alg, t in list(runs[runs.dataset == d].groupby("algorithm")) + \
                [(n, arch[(arch.dataset == d) & (arch.algorithm == n)]) for n in
                 ("AM-DE-IFCM", "DE-IFCM", "PSO-IFCM", "IFCM", "K-Means")]:
            summ.append(dict(dataset=d, algorithm=alg, J_mean=t.J.mean(), J_sd=t.J.std(),
                             ari_mean=t.adjusted_rand.mean(), ari_sd=t.adjusted_rand.std(),
                             acc_mean=t.accuracy.mean()))
        def vec(name, col):
            src = runs if name.replace("-Refined", "") in VARIANTS else arch
            t = src[(src.dataset == d) & (src.algorithm == name)].set_index("seed").loc[list(SEEDS)]
            return t[col].to_numpy()
        block = []
        for a_, b_, col in (("SHADE-IFCM", "AM-DE-IFCM", "J"), ("L-SHADE-IFCM", "AM-DE-IFCM", "J"),
                            ("SHADE-IFCM", "DE-IFCM", "J"), ("SHADE-IFCM", "L-SHADE-IFCM", "J"),
                            ("SHADE-IFCM", "AM-DE-IFCM", "adjusted_rand"),
                            ("L-SHADE-IFCM", "AM-DE-IFCM", "adjusted_rand"),
                            ("L-SHADE-IFCM", "IFCM", "adjusted_rand"),
                            ("SHADE-IFCM-Refined", "IFCM", "adjusted_rand"),
                            ("jSO-IFCM", "AM-DE-IFCM", "J"), ("jSO-IFCM", "L-SHADE-IFCM", "J"),
                            ("jSO-IFCM", "AM-DE-IFCM", "adjusted_rand"), ("jSO-IFCM", "IFCM", "adjusted_rand"),
                            ("L-SHADE-SR-IFCM", "AM-DE-IFCM", "J"), ("L-SHADE-SR-IFCM", "L-SHADE-IFCM", "J"),
                            ("L-SHADE-SR-IFCM", "AM-DE-IFCM", "adjusted_rand"),
                            ("L-SHADE-SR-IFCM", "IFCM", "adjusted_rand")):
            x, z = vec(a_, col), vec(b_, col)
            diff = x - z
            p = 1.0 if np.allclose(diff, 0) else wilcoxon(x, z, zero_method="wilcox", method="approx").pvalue
            block.append(dict(dataset=d, comparison=f"{a_} vs {b_}", metric=col, mean_diff=diff.mean(),
                              wins=int((diff < 0).sum() if col == "J" else (diff > 0).sum()), p=p))
        ph = holm([r["p"] for r in block])
        for r, q in zip(block, ph):
            r["p_holm"] = q
        tests += block
    summ = pd.DataFrame(summ)
    ifj = arch[arch.algorithm == "IFCM"][["dataset", "seed", "J"]].rename(columns={"J": "J_ifcm"})
    gaps = []
    for name, src in [("AM-DE-IFCM", arch)] + [(v + suf, runs) for v in VARIANTS for suf in ("", "-Refined")]:
        t = src[src.algorithm == name].merge(ifj, on=["dataset", "seed"])
        t = t.assign(gap=100 * (t.J - t.J_ifcm) / t.J_ifcm)
        g = t.groupby("dataset").agg(gap_mean=("gap", "mean"), below_ifcm=("gap", lambda v: int((v < -1e-3).sum())))
        gaps.append(g.reset_index().assign(algorithm=name))
    summ = summ.merge(pd.concat(gaps), on=["dataset", "algorithm"], how="left")
    summ.to_csv(a.output / "summary.csv", index=False)
    pd.DataFrame(tests).to_csv(a.output / "tests.csv", index=False)
    print(summ.round(4).to_string(index=False))
    print(pd.DataFrame(tests).to_string(index=False))


if __name__ == "__main__":
    main()
