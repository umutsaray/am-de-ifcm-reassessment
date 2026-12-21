"""Preprocessing sensitivity replication (manuscript Section 4.6).

The primary pipeline (src/data/uci_new.py) passes binary columns through unchanged. This script
re-creates the Heart Disease (Cleveland) and Dermatology matrices with every non-categorical column,
binary ones included, z-scored, re-runs all eleven configurations over the 30 seeds, and repeats
the Wilcoxon-Holm families of scripts/03_statistics.py on the new runs.

New-Thyroid has no binary columns, so its matrix is identical to the primary one and its archived
runs are reused by default (pass --rerun-thyroid to run it again).

Column order follows the independent replication reported in the manuscript: all non-categorical
columns in their UCI order, z-scored, followed by the one-hot columns of the categorical variables.

Usage:
    python scripts/06_sensitivity.py [--output results/sensitivity] [--workers 2] [--seeds ...]
    python scripts/06_sensitivity.py --stats-only   # recompute statistics from results/sensitivity/runs_sensitivity.csv
Requires data/raw/ from scripts/00_download_data.py. A full run is 660 (or 990) runs.
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import SEEDS, CONFIGS
from src.runner import run_algorithm
from src.clustering.cluster_label_mapping import map_clusters_to_labels
from src.metrics.classification_metrics import compute_classification_metrics
from src.metrics.clustering_validity import compute_clustering_metrics

RAW = Path("data/raw")
HEART = "age sex cp trestbps chol fbs restecg thalach exang oldpeak slope ca thal target".split()
HEART_CATS = ["cp", "restecg", "slope", "thal"]


def matrix(dataset):
    """Return X, y with binary columns standardized together with the numeric ones."""
    if dataset == "Heart Disease (Cleveland)":
        d = pd.read_csv(RAW / "processed.cleveland.data", header=None, names=HEART, na_values="?")
        d = d.dropna(subset=["ca", "thal"]).reset_index(drop=True)
        y = (d.target > 0).astype(int).to_numpy()
        num = [c for c in HEART[:-1] if c not in HEART_CATS]
        parts = [StandardScaler().fit_transform(d[num].astype(float))]
        for c in HEART_CATS:
            parts.append(pd.get_dummies(d[c].astype(float), dtype=float).to_numpy())
        return np.hstack(parts), y
    if dataset == "Dermatology":
        d = pd.read_csv(RAW / "dermatology.data", header=None, na_values="?")
        y = d[34].to_numpy(int) - 1
        f = d.iloc[:, :34].astype(float)
        f = f.fillna(f.median())
        return StandardScaler().fit_transform(f), y
    if dataset == "New-Thyroid":
        d = pd.read_csv(RAW / "new-thyroid.data", header=None)
        return StandardScaler().fit_transform(d.iloc[:, 1:6].astype(float)), d[0].to_numpy(int) - 1
    raise KeyError(dataset)


_CACHE = {}


def run(task):
    dataset, algorithm, seed = task
    if dataset not in _CACHE:
        _CACHE[dataset] = matrix(dataset)
    X, y = _CACHE[dataset]
    result = run_algorithm(algorithm, X, len(np.unique(y)), seed)
    labels, _ = map_clusters_to_labels(y, result.labels)
    row = dict(dataset=dataset, algorithm=algorithm, seed=seed)
    row.update(compute_classification_metrics(y, labels))
    row.update(compute_clustering_metrics(X, y, result.labels))
    for field in ("final_de_objective", "final_objective", "final_pso_objective", "fitness_evaluations",
                  "final_F", "n_overrides"):
        row[field] = result.extra.get(field, np.nan)
    row["occupied_clusters"] = len(np.unique(result.labels))
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", type=Path, default=Path("results/sensitivity"))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("WORKERS", 1)))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--rerun-thyroid", action="store_true")
    ap.add_argument("--stats-only", action="store_true")
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    cp = a.output / "runs_sensitivity.csv"
    rows = pd.read_csv(cp, float_precision="round_trip").to_dict("records") if cp.exists() else []
    if a.stats_only:
        statistics(pd.DataFrame(rows), a.output / "statistics", a.rerun_thyroid)
        return
    done = {(r["dataset"], r["algorithm"], r["seed"]) for r in rows}
    datasets = ["Heart Disease (Cleveland)", "Dermatology"] + (["New-Thyroid"] if a.rerun_thyroid else [])
    todo = [(d, c, s) for d in datasets for c in a.configs for s in a.seeds if (d, c, s) not in done]
    print(f"{len(todo)} runs to do", flush=True)
    with ProcessPoolExecutor(a.workers) as pool:
        for i in range(0, len(todo), 22):
            rows.extend(pool.map(run, todo[i:i + 22]))
            pd.DataFrame(rows).to_csv(cp.with_suffix(".tmp"), index=False)
            cp.with_suffix(".tmp").replace(cp)
            print(f"{len(rows)} runs written", flush=True)
    statistics(pd.DataFrame(rows), a.output / "statistics", a.rerun_thyroid)


def statistics(runs, out, rerun_thyroid=False):
    """Same families (A-D) and Friedman tests as scripts/03_statistics.py, on the sensitivity runs."""
    from src.metrics.inference import analyze
    datasets = ["Heart Disease (Cleveland)", "New-Thyroid", "Dermatology"]
    if not rerun_thyroid and not (runs.dataset == "New-Thyroid").any():
        prim = pd.read_csv("results/runs_all.csv", float_precision="round_trip")
        runs = pd.concat([runs, prim[prim.dataset == "New-Thyroid"]], ignore_index=True)
    runs = runs.copy()
    # J = objective of the optimizer's best solution before refinement; IFCM: its converged objective
    runs["J"] = runs.final_de_objective
    if "final_pso_objective" in runs:
        runs["J"] = runs.J.fillna(runs.final_pso_objective)
    pso = runs.algorithm.eq("PSO-IFCM")
    runs.loc[pso, "J"] = runs.loc[pso, "J"].fillna(runs.loc[pso, "final_objective"])
    ifcm = runs.algorithm.eq("IFCM")
    runs.loc[ifcm, "J"] = runs.loc[ifcm, "final_objective"]
    analyze(runs, datasets, out)
    occ = runs.groupby(["dataset", "algorithm"]).occupied_clusters.agg(["min", "median", "max"]) \
        if "occupied_clusters" in runs else None
    if occ is not None:
        occ.reset_index().to_csv(out / "occupied_clusters.csv", index=False)

if __name__ == "__main__":
    main()
