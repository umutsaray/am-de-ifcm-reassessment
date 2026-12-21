"""Supervised reference and SHAP comparison of diagnosis-driving versus cluster-driving features (Section 4.8).

1. Supervised reference. A random forest (500 trees) is trained on the diagnostic labels of each processed
   matrix and evaluated with 5 x 5 repeated stratified cross-validation (accuracy, macro-F1). This estimates
   how learnable the diagnosis is from the same features the clustering methods see.
2. SHAP comparison. A random forest of the same form is trained to reproduce cluster labels (surrogate
   model). Fidelity is its cross-validated accuracy in predicting those labels. Mean |SHAP| values
   (TreeExplainer, averaged over samples and classes) are computed for the diagnosis model and for each
   surrogate, and the two importance profiles are compared with Spearman correlation and top-5 overlap.
   SHAP explains the surrogate, not the clustering algorithm itself.

Clusterings explained: IFCM (seed 42; IFCM reached the same partition on every seed), k-means (seed 42) and
AM-DE-IFCM (all 30 seeds; profiles averaged after normalization). Cluster labels are recomputed with
src.runner and checked against the archived objective values.

Usage:
    python scripts/08_supervised_shap.py [--output results/supervised_shap] [--am-seeds 30]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_score, cross_validate

from src.config import DATASETS, SEEDS
from src.data.prepare import load
from src.runner import run_algorithm

N_TREES = 500


def rf(seed=0):
    return RandomForestClassifier(n_estimators=N_TREES, random_state=seed, n_jobs=1)


def mean_abs_shap(X, y):
    model = rf().fit(X, y)
    sv = shap.TreeExplainer(model).shap_values(X)
    sv = np.asarray(sv)
    if sv.ndim == 3 and sv.shape[0] == X.shape[0]:       # (n, p, k)
        imp = np.abs(sv).mean(axis=(0, 2))
    elif sv.ndim == 3:                                     # (k, n, p)
        imp = np.abs(sv).mean(axis=(0, 1))
    else:
        imp = np.abs(sv).mean(axis=0)
    return imp / imp.sum()


def fidelity(X, labels):
    counts = np.bincount(labels)
    k = int(min(5, counts[counts > 0].min()))
    if k < 2:
        return np.nan
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=0)
    return cross_val_score(rf(), X, labels, cv=cv, scoring="accuracy").mean()


def compare(ref, imp, names):
    rho = spearmanr(ref, imp).statistic
    top_ref = set(np.argsort(ref)[::-1][:5]); top = set(np.argsort(imp)[::-1][:5])
    return rho, len(top_ref & top), ", ".join(names[i] for i in np.argsort(imp)[::-1][:5])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", type=Path, default=Path("results/supervised_shap"))
    ap.add_argument("--am-seeds", type=int, default=30)
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv("results/runs_all.csv")
    base = pd.read_csv("results/reference_baselines.csv")
    sup, shp, prof = [], [], []
    for d in DATASETS:
        X, y = load(d)
        names = np.array(pd.read_csv(Path("data/processed") / f"{d}_X.csv", nrows=0).columns)
        k = len(np.unique(y))
        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)
        res = cross_validate(rf(), X, y, cv=cv, scoring={"acc": "accuracy", "f1": "f1_macro"})
        sup.append(dict(dataset=d, n=len(y), p=X.shape[1], k=k,
                        majority=np.bincount(y).max() / len(y),
                        rf_accuracy=res["test_acc"].mean(), rf_accuracy_sd=res["test_acc"].std(),
                        rf_macro_f1=res["test_f1"].mean(), rf_macro_f1_sd=res["test_f1"].std()))
        ref = mean_abs_shap(X, y)
        prof.append(pd.DataFrame(dict(dataset=d, model="Diagnosis (RF)", feature=names, importance=ref)))
        print(d, "supervised acc", round(sup[-1]["rf_accuracy"], 3), flush=True)
        targets = []
        for alg in ("IFCM", "K-Means"):
            r = run_algorithm(alg, X, k, 42)
            targets.append((alg, [r.labels]))
        am_labels = []
        for s in SEEDS[:a.am_seeds]:
            r = run_algorithm("AM-DE-IFCM", X, k, s)
            arch = runs[(runs.dataset == d) & (runs.algorithm == "AM-DE-IFCM") & (runs.seed == s)].final_de_objective
            assert len(arch) == 1 and abs(arch.iloc[0] - r.extra["final_de_objective"]) < 1e-6, (d, s)
            am_labels.append(r.labels)
        targets.append(("AM-DE-IFCM", am_labels))
        for alg, label_sets in targets:
            imps, fids, occ = [], [], []
            for lab in label_sets:
                lab = np.unique(lab, return_inverse=True)[1]
                occ.append(len(np.unique(lab)))
                fids.append(fidelity(X, lab))
                imps.append(mean_abs_shap(X, lab) if len(np.unique(lab)) > 1 else np.full(X.shape[1], np.nan))
            imp = np.nanmean(np.vstack(imps), axis=0)
            rho, overlap, top = compare(ref, imp, names)
            per_run = [spearmanr(ref, v).statistic for v in imps]
            shp.append(dict(dataset=d, clustering=alg, runs=len(label_sets), occupied_clusters=np.median(occ),
                            surrogate_fidelity=np.nanmean(fids), spearman_with_diagnosis=rho,
                            spearman_per_run_mean=np.nanmean(per_run), top5_overlap=overlap, top5_features=top))
            prof.append(pd.DataFrame(dict(dataset=d, model=f"{alg} clusters (surrogate RF)", feature=names, importance=imp)))
        print(pd.DataFrame(shp)[lambda t: t.dataset == d].to_string(index=False), flush=True)
    pd.DataFrame(sup).to_csv(a.output / "supervised_reference.csv", index=False)
    pd.DataFrame(shp).to_csv(a.output / "shap_comparison.csv", index=False)
    pd.concat(prof).to_csv(a.output / "shap_profiles.csv", index=False)


if __name__ == "__main__":
    main()
