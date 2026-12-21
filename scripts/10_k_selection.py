"""Choosing the number of clusters without the diagnostic labels (reviewer-style check).

The main experiments set k to the number of diagnostic classes. Here k is varied over 2..8 and selected by
internal validity indices that do not see the labels:
  * silhouette (Euclidean, hard labels) for IFCM and k-means;
  * Xie-Beni index (fuzzy, effective IFCM memberships, m = 2) for IFCM; lower is better.
For each dataset and rule the selected k, the number of occupied clusters and the ARI/NMI of the selected
partition against the diagnosis are reported, together with the ARI at the class-matched k.
IFCM uses seed 42 (it reached the same partition on all seeds at the class-matched k); k-means uses
n_init = 20, seed 42.

Usage:
    python scripts/10_k_selection.py [--output results/k_selection]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

from src.config import DATASETS
from src.data.prepare import load
from src.runner import run_algorithm

KS = range(2, 9)


def xie_beni(X, centers, U, m=2.0):
    d2 = ((X[:, None, :] - centers[None]) ** 2).sum(-1)
    num = ((U ** m) * d2).sum()
    c2 = ((centers[:, None] - centers[None]) ** 2).sum(-1)
    np.fill_diagonal(c2, np.inf)
    return num / (len(X) * c2.min())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=Path("results/k_selection"))
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    grid, sel = [], []
    for d in DATASETS:
        X, y = load(d)
        k_true = len(np.unique(y))
        for alg in ("IFCM", "K-Means"):
            for k in KS:
                r = run_algorithm(alg, X, k, 42)
                lab = r.labels
                occ = len(np.unique(lab))
                sil = silhouette_score(X, lab) if occ > 1 else np.nan
                xb = xie_beni(X, r.centers, r.memberships) if alg == "IFCM" else np.nan
                grid.append(dict(dataset=d, algorithm=alg, k=k, k_true=k_true, occupied=occ, silhouette=sil,
                                 xie_beni=xb, ari=adjusted_rand_score(y, lab),
                                 nmi=normalized_mutual_info_score(y, lab)))
        g = pd.DataFrame(grid)
        g = g[g.dataset == d]
        print(g.round(3).to_string(index=False), flush=True)
        for alg, idx, best in (("IFCM", "silhouette", "max"), ("IFCM", "xie_beni", "min"),
                               ("K-Means", "silhouette", "max")):
            t = g[g.algorithm == alg].dropna(subset=[idx])
            row = t.loc[t[idx].idxmax() if best == "max" else t[idx].idxmin()]
            at_true = g[(g.algorithm == alg) & (g.k == k_true)].iloc[0]
            sel.append(dict(dataset=d, algorithm=alg, index=idx, k_true=k_true, k_selected=int(row.k),
                            occupied=int(row.occupied), ari_selected=row.ari, nmi_selected=row.nmi,
                            ari_at_k_true=at_true.ari, nmi_at_k_true=at_true.nmi))
    pd.DataFrame(grid).to_csv(a.output / "grid.csv", index=False)
    s = pd.DataFrame(sel)
    s.to_csv(a.output / "selected.csv", index=False)
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
