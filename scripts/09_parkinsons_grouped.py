"""Subject-grouped re-evaluation of the Parkinsons supervised reference (reviewer-style check, Section 4.8).

The Parkinsons file holds several voice recordings per subject (name field phon_R01_Sxx_y). Record-level
cross-validation lets recordings of one subject fall in both training and test folds, which can inflate
accuracy. This script repeats the random-forest reference and the surrogate fidelity estimates with
StratifiedGroupKFold (5 folds x 5 repeats, subjects as groups) and reports them next to the record-level
values. Clustering itself is unsupervised and is not affected.

Usage:
    python scripts/09_parkinsons_grouped.py [--output results/supervised_shap]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, cross_validate

from src.config import SEEDS
from src.data.prepare import load
from src.runner import run_algorithm

D = "Parkinsons"


def rf():
    return RandomForestClassifier(n_estimators=500, random_state=0, n_jobs=-1)


def grouped_cv(X, y, groups, repeats=5):
    acc, f1 = [], []
    for rep in range(repeats):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=rep)
        res = cross_validate(rf(), X, y, groups=groups, cv=cv, scoring={"acc": "accuracy", "f1": "f1_macro"})
        acc += list(res["test_acc"]); f1 += list(res["test_f1"])
    return np.mean(acc), np.std(acc), np.mean(f1), np.std(f1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=Path("results/supervised_shap"))
    a = ap.parse_args()
    raw = pd.read_csv("data/raw/parkinsons.data")
    groups = raw.name.str.extract(r"(S\d+)")[0].to_numpy()
    X, y = load(D)
    assert (raw.status.to_numpy() == y).all()
    subj = pd.DataFrame(dict(g=groups, y=y)).groupby("g").y.first()
    rows = []
    m = grouped_cv(X, y, groups)
    rows.append(dict(target="Diagnosis", cv="subject-grouped", n_subjects=len(subj),
                     subject_majority=subj.value_counts(normalize=True).max(),
                     accuracy=m[0], accuracy_sd=m[1], macro_f1=m[2], macro_f1_sd=m[3]))
    k = 2
    for alg, seeds in (("IFCM", [42]), ("K-Means", [42]), ("AM-DE-IFCM", SEEDS)):
        accs = []
        for s in seeds:
            lab = np.unique(run_algorithm(alg, X, k, s).labels, return_inverse=True)[1]
            if len(np.unique(lab)) < 2:
                continue
            accs.append(grouped_cv(X, lab, groups, repeats=1)[0])
        rows.append(dict(target=f"{alg} clusters (surrogate fidelity)", cv="subject-grouped",
                         n_subjects=len(subj), accuracy=np.mean(accs), runs=len(accs)))
        print(rows[-1], flush=True)
    # cluster purity at subject level: do clusters split subjects?
    lab = run_algorithm("IFCM", X, k, 42).labels
    split = pd.DataFrame(dict(g=groups, c=lab)).groupby("g").c.nunique()
    rows.append(dict(target="IFCM: subjects whose recordings fall in >1 cluster", cv="-",
                     n_subjects=len(subj), accuracy=float((split > 1).mean())))
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv(a.output / "parkinsons_subject_grouped.csv", index=False)


if __name__ == "__main__":
    main()
