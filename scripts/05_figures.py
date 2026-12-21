"""Draw Figures 1-3 of the manuscript from the archived (or reproduced) run tables.

Figure 1  Mutation scale F chosen by the success-rate rule (AM-DE-IFCM), median and IQR per generation.
Figure 2  Relative gap of each run's objective J to the plain IFCM objective (DE / PSO / AM-DE).
Figure 3  Final IFCM objective versus ARI on Parkinsons and Dermatology.
Figure 4  Normalized mean |SHAP| of the diagnosis model and of cluster surrogates (needs scripts/08 output).

Usage:
    python scripts/05_figures.py [--runs results/runs_all.csv] [--baselines results/reference_baselines.csv]
                                 [--windows results/windows.csv] [--output results/figures]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATASETS = [("Breast Cancer Wisconsin", "Breast Cancer"), ("Chronic Kidney Disease (corrected)", "CKD (corrected)"),
            ("Parkinsons", "Parkinsons"), ("Heart Disease (Cleveland)", "Heart (Cleveland)"),
            ("New-Thyroid", "New-Thyroid"), ("Dermatology", "Dermatology")]
C1, C2, C3, GRID, TXT, TXT2 = "#257de0", "#f47230", "#00b894", "#e6e6e6", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2,
                     "ytick.color": TXT2, "font.family": "DejaVu Sans"})


def load_runs(runs_path, baselines_path):
    runs = pd.read_csv(runs_path, float_precision="round_trip")
    if baselines_path and Path(baselines_path).exists():
        base = pd.read_csv(baselines_path, float_precision="round_trip")
        keys = set(zip(runs.dataset, runs.algorithm, runs.seed))
        base = base[[k not in keys for k in zip(base.dataset, base.algorithm, base.seed)]]
        runs = pd.concat([runs, base], ignore_index=True)
    # J = objective of the optimizer's best solution before refinement
    J = runs.get("final_de_objective")
    J = J.fillna(runs.get("final_pso_objective")) if "final_pso_objective" in runs else J
    runs["J"] = J.fillna(runs.final_objective)
    return runs


def figure1(windows, out):
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.2), sharex=True, sharey=True)
    for ax, (ds, name) in zip(axs.flat, DATASETS):
        w = windows[(windows.dataset == ds) & (windows.algorithm == "AM-DE-IFCM")]
        g = w.groupby("generation").next_scale
        x = np.r_[0, g.median().index]
        med, q1, q3 = (np.r_[0.1, s.values] for s in (g.median(), g.quantile(.25), g.quantile(.75)))
        ax.fill_between(x, q1, q3, color=C1, alpha=0.18, lw=0)
        ax.plot(x, med, color=C1, lw=2)
        ax.axhline(0.1, color=TXT2, lw=1, ls=(0, (3, 3)))
        ax.set_title(name, fontsize=9, color=TXT)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_ylim(0, 0.95)
    axs[0, 0].text(98, 0.13, "fixed F = 0.1", ha="right", fontsize=7.5, color=TXT2)
    for ax in axs[1]:
        ax.set_xlabel("Generation")
    for ax in axs[:, 0]:
        ax.set_ylabel("Mutation scale F")
    fig.tight_layout()
    fig.savefig(out / "fig1_F_trajectory.png", dpi=600)
    plt.close(fig)


def figure2(runs, out):
    ifcm = runs[runs.algorithm == "IFCM"].groupby("dataset").final_objective.mean()
    methods = [("DE-IFCM", C1), ("PSO-IFCM", C2), ("AM-DE-IFCM", C3)]
    rng = np.random.default_rng(0)
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.4))
    for ax, (ds, name) in zip(axs.flat, DATASETS):
        for i, (alg, col) in enumerate(methods):
            v = runs[(runs.dataset == ds) & (runs.algorithm == alg)].J
            gap = (v - ifcm[ds]) / ifcm[ds] * 100
            ax.scatter(i + rng.uniform(-.18, .18, len(gap)), gap, s=10, color=col, alpha=.75, lw=0)
            ax.plot([i - .28, i + .28], [gap.median()] * 2, color=TXT, lw=1.5)
        ax.axhline(0, color=TXT2, lw=1, ls=(0, (3, 3)))
        ax.set_xticks(range(3))
        ax.set_xticklabels(["DE", "PSO", "AM-DE"], fontsize=8)
        ax.set_title(name, fontsize=9, color=TXT)
        ax.grid(axis="y", color=GRID, lw=0.8)
    for ax in axs[:, 0]:
        ax.set_ylabel("Gap to IFCM objective (%)")
    axs[0, 0].text(-0.45, -0.6, "IFCM solution", ha="left", va="top", fontsize=7.5, color=TXT2)
    axs[0, 0].set_ylim(-2.2, None)
    fig.tight_layout()
    fig.savefig(out / "fig2_gap_to_ifcm.png", dpi=600)
    plt.close(fig)


def figure3(runs, out):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.5))
    for ax, ds in zip(axs, ["Parkinsons", "Dermatology"]):
        d = runs[runs.dataset == ds]
        groups = [("Unrefined DE / PSO / AM-DE", d[d.algorithm.isin(["DE-IFCM", "PSO-IFCM", "AM-DE-IFCM", "AM-DE-IFCM+D"])], C1),
                  ("Refined (DE/PSO/AM-DE + IFCM)", d[d.algorithm.str.endswith("Refined")], C2),
                  ("IFCM, random start", d[d.algorithm == "IFCM"], C3)]
        for label, g, col in groups:
            ax.scatter(g.final_objective, g.adjusted_rand, s=12, color=col, alpha=.7, lw=0, label=label)
        ax.set_xlabel("Final IFCM objective J (lower = better optimum)")
        ax.set_title(ds, fontsize=9, color=TXT)
        ax.grid(color=GRID, lw=0.8)
    axs[0].set_ylabel("ARI with diagnosis")
    h, l = axs[1].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, fontsize=7.5, frameon=False, loc="upper center", markerscale=1.5)
    p = runs[(runs.dataset == "Parkinsons") & (runs.algorithm == "IFCM")]
    axs[0].annotate("IFCM and all refined\nruns coincide here", xy=(p.final_objective.mean(), p.adjusted_rand.mean()),
                    xytext=(2120, -0.02), fontsize=7.5, color=TXT2,
                    arrowprops=dict(arrowstyle="-", color=TXT2, lw=0.8))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out / "fig3_objective_vs_ari.png", dpi=600)
    plt.close(fig)


def figure4(profiles_path, out):
    """Normalized mean |SHAP| of the diagnosis model and of the cluster surrogates (Parkinsons, Dermatology)."""
    prof = pd.read_csv(profiles_path)
    series = [("Diagnosis (RF)", "Diagnosis model", C1),
              ("IFCM clusters (surrogate RF)", "IFCM clusters", C2),
              ("AM-DE-IFCM clusters (surrogate RF)", "AM-DE-IFCM clusters", C3)]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 4.0))
    for ax, ds in zip(axs, ["Parkinsons", "Dermatology"]):
        d = prof[prof.dataset == ds]
        top = (d[d.model == "Diagnosis (RF)"].sort_values("importance", ascending=False).feature.head(8).tolist())
        y = np.arange(len(top))[::-1]
        h = 0.26
        for i, (model, label, col) in enumerate(series):
            v = d[d.model == model].set_index("feature").importance.reindex(top).to_numpy()
            ax.barh(y + (1 - i) * h, v, height=h, color=col, label=label, lw=0)
        ax.set_yticks(y)
        ax.set_yticklabels([t.replace("_", " ") for t in top], fontsize=7.5)
        ax.set_title(ds, fontsize=9, color=TXT)
        ax.set_xlabel("Normalized mean |SHAP|")
        ax.grid(axis="x", color=GRID, lw=0.8)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, fontsize=7.5, frameon=False, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / "fig4_shap_profiles.png", dpi=600)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="results/runs_all.csv")
    ap.add_argument("--baselines", default="results/reference_baselines.csv")
    ap.add_argument("--windows", default="results/windows.csv")
    ap.add_argument("--shap", default="results/supervised_shap/shap_profiles.csv")
    ap.add_argument("--output", type=Path, default=Path("results/figures"))
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    runs = load_runs(a.runs, a.baselines)
    figure1(pd.read_csv(a.windows, float_precision="round_trip"), a.output)
    figure2(runs, a.output)
    figure3(runs, a.output)
    if Path(a.shap).exists():
        figure4(a.shap, a.output)
    print(f"Figures written to {a.output}")


if __name__ == "__main__":
    main()
