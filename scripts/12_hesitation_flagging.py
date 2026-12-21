"""Does IFCM hesitation flag the patients whose cluster disagrees with the diagnosis? (reviewer-style check)

For IFCM (seed 42) and AM-DE-IFCM+D-Refined (all 30 seeds) on each dataset, every patient gets
  * hesitation at the assigned cluster (pi_ij of the arg-max cluster),
  * total hesitation (sum over clusters),
  * 1 - maximum effective membership, and
  * 1 - (top-1 minus top-2 effective membership) (membership margin),
and the AUROC of each score for discriminating mis-mapped patients (Hungarian-mapped cluster label !=
diagnosis) from correctly mapped ones is computed. The share of mis-mapped patients among the 10% with the
highest assigned-cluster hesitation is also reported. With Chaira's Sugeno generator the hesitation is a
deterministic function of the membership, so the membership-based scores act as a reference for whether
hesitation adds information.

Usage:
    python scripts/12_hesitation_flagging.py [--output results/hesitation]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import DATASETS, SEEDS, IFCM_PARAMS
from src.clustering.cluster_label_mapping import map_clusters_to_labels
from src.clustering.fcm import memberships_from_centers
from src.clustering.ifcm import intuitionistic_degrees
from src.data.prepare import load
from src.runner import run_algorithm


def scores(X, centers):
    mu = memberships_from_centers(X, centers, 2.0)
    _, pi, eff = intuitionistic_degrees(mu, alpha=IFCM_PARAMS["alpha"], beta=IFCM_PARAMS["beta"])
    lab = eff.argmax(1)
    s = np.sort(eff, 1)
    return lab, dict(hesitation_assigned=pi[np.arange(len(X)), lab], hesitation_total=pi.sum(1),
                     one_minus_max_membership=1 - s[:, -1], one_minus_margin=1 - (s[:, -1] - s[:, -2]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=Path("results/hesitation"))
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in DATASETS:
        X, y = load(d)
        k = len(np.unique(y))
        for alg, seeds in (("IFCM", [42]), ("AM-DE-IFCM+D-Refined", SEEDS)):
            acc = {}
            for s in seeds:
                r = run_algorithm(alg, X, k, s)
                lab, sc = scores(X, r.centers)
                assert (lab == r.labels).all()
                mapped, _ = map_clusters_to_labels(y, lab)
                wrong = (mapped != y).astype(int)
                for name, v in sc.items():
                    au = roc_auc_score(wrong, v) if 0 < wrong.sum() < len(y) else np.nan
                    top = v >= np.quantile(v, 0.9)
                    acc.setdefault(name, []).append((au, wrong[top].mean(), wrong.mean()))
            for name, vals in acc.items():
                v = np.array(vals)
                rows.append(dict(dataset=d, clustering=alg, runs=len(seeds), score=name,
                                 auroc=np.nanmean(v[:, 0]), auroc_sd=np.nanstd(v[:, 0]),
                                 mismapped_rate_top10=v[:, 1].mean(), mismapped_rate_overall=v[:, 2].mean()))
        print(pd.DataFrame(rows)[lambda t: t.dataset == d].round(3).to_string(index=False), flush=True)
    pd.DataFrame(rows).to_csv(a.output / "flagging.csv", index=False)


if __name__ == "__main__":
    main()
