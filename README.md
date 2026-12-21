# Does a Better Optimizer Yield a Better Diagnosis? An Equal-Budget Reassessment of Metaheuristic-Initialized Intuitionistic Fuzzy Clustering with Success-Rate Adaptive Differential Evolution

This repository compares success-rate adaptive differential evolution with seven reference clustering methods on six medical datasets. It reports the IFCM objective before local refinement, external agreement with diagnostic labels, and variability across 30 paired seeds. The manuscript is under review. Citation information will be updated after acceptance.

## Installation

Use Python 3.12. Run all commands from the repository root. The validation platform is recorded in environment.txt.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

On Windows activate the environment with `.venv\Scripts\activate`. Set both thread-count variables to 1 before starting Python.

## Quick verification

```bash
python scripts/00_download_data.py
python scripts/01_preprocess.py
python -m pytest -q
python scripts/02_run_experiments.py --datasets "New-Thyroid" --seeds 42 --configs "AM-DE-IFCM+D" --output reproduced/quick
```

Allow around a minute after installation, excluding downloading. The tests check all six feature matrix shapes, all published optimizer budgets and seed-42 bitwise equality to fixed-F DE on the three original datasets when adaptation is disabled. Manual offline download instructions and dataset credits are in [data/README.md](data/README.md).

## Full reproduction

```bash
python scripts/00_download_data.py
python scripts/01_preprocess.py
python scripts/02_run_experiments.py
python scripts/03_statistics.py --runs reproduced/runs_all.csv --output reproduced/statistics
python scripts/04_tables.py --runs reproduced/runs_all.csv --windows reproduced/windows.csv --output reproduced/tables
python scripts/05_figures.py --runs reproduced/runs_all.csv --windows reproduced/windows.csv --output reproduced/figures
python scripts/06_sensitivity.py --output reproduced/sensitivity --workers 2
python scripts/07_parameter_sensitivity.py --n-seeds 30 --workers 2 --output reproduced/parameter_sensitivity
python scripts/08_supervised_shap.py --output reproduced/supervised_shap
python scripts/09_parkinsons_grouped.py --output reproduced/supervised_shap
python scripts/10_k_selection.py --output reproduced/k_selection
python scripts/11_shade_comparison.py --workers 2 --output reproduced/shade
python scripts/12_hesitation_flagging.py --output reproduced/hesitation
python scripts/13_runtime.py --output reproduced/runtime
```

Scripts 09–13 (releases v1.3.0–v1.3.1) answer reviewer-style checks; 09 needs `data/raw/parkinsons.data` for the subject codes. To rerun the seven original configurations on the three original datasets instead of using `results/reference_baselines.csv`, run `python scripts/02_run_experiments.py --datasets "Breast Cancer Wisconsin" "Chronic Kidney Disease (corrected)" Parkinsons --configs K-Means FCM IFCM DE-IFCM DE-IFCM-Refined PSO-IFCM PSO-IFCM-Refined`.

The serial runner writes a checkpoint after each complete dataset/configuration/seed triple. Use the same output directory to resume. The default schedule comprises 360 adaptive configurations on the original three datasets and 990 runs of all 11 configurations on the three added datasets. The 630 historical baseline measurements are supplied separately in results/reference_baselines.csv and joined by dataset, algorithm and seed. A fresh baseline run can be requested explicitly with --configs. For a serial full run allow approximately 0.5–2 hours on a recent server CPU, depending on numerical libraries and load. This is a planning estimate. The release check repeats three selected runs and the regression tests.

## Parameters

| Method | Fixed parameters |
|---|---|
| IFCM | m=2, α=β=0.5, ε=1e−12, tolerance=1e−5, maximum 300 iterations |
| DE/rand/1/bin | Population 50, 100 evaluation batches including initialization, CR=0.9, initial F=0.1 |
| AM-DE-IFCM | Rechenberg window of 5 generations, c=1.22, F bounds [0.1, 0.9] |
| AM-DE-IFCM+D | Adds the surviving-population diversity trigger D/D₀ < 0.1 |
| AM-DE-IFCM+H | Adds the surviving-population hesitation trigger H/H₀ < 0.9 |
| AM-DE-IFCM+D-Refined | Diversity adaptation followed by local IFCM, maximum 300 iterations |
| PSO-IFCM | 50 particles, inertia 0.7, cognitive and social coefficients 1.5 each |
| SHADE-IFCM | current-to-pbest/1 with archive (≤ current population), success-history memory H = 50, p ~ U[2/Np, 0.2], midpoint bound repair |
| L-SHADE-IFCM | As SHADE with linear population reduction 50 → 4 over the budget, H = 6, p = 0.11 |
| jSO-IFCM | L-SHADE-type with H = 5 (M_F = 0.3, M_CR = 0.8, last slot fixed at 0.9), weighted current-to-pbest (Fw = 0.7F/0.8F/1.2F), p 0.25 → 0.125, early CR/F bounds, population 50 → 4 |
| L-SHADE-SR-IFCM | L-SHADE with F ~ Cauchy(SR^(1/4), 0.1), SR = success fraction of the previous generation (Stanovov and Semenkin, 2024) |
| Optimizer budget | 5,000 evaluations including initialization. Local refinement iterations reported separately from this budget |

## Manuscript mapping

Paths for the three numbered CSVs below are relative to `results/tables/`. Run scripts 00 and 01 to prepare the matrices, then 03 and 04 to rebuild the statistics and tables from the archived runs.

| Manuscript item | Output or source |
|---|---|
| Table 1 | Literature comparison, authored in the manuscript. |
| Table 2 | `table2_datasets.csv` uses script 01's processed matrices and labels to report n, p, k, class sizes and the majority fraction. |
| Table 3 | `table3_objective.csv` reports mean J ± sample SD over 30 seeds. Plain IFCM uses its final objective. DE and PSO use their best pre-refinement IFCM objectives. Historical unrefined PSO records store this same value as final_objective. |
| Table 4 | `table4_agreement.csv` reports mean ARI (sample SD) / mean accuracy. The Refined column gives the common displayed result on five datasets. Dermatology lists DE-IFCM-Refined, PSO-IFCM-Refined and AM-DE-IFCM+D-Refined in that order. |
| Table 7 | Reporting recommendations, authored in the manuscript. |
| Figure 1 | Generation-wise F for AM-DE-IFCM, median and IQR in six panels. Source: results/windows.csv. Window updates take effect in the following generation. |
| Figure 2 | Run-level percentage difference in J relative to plain IFCM on the same dataset and seed for DE, PSO and adaptive DE. Sources: results/runs_all.csv and results/reference_baselines.csv. |
| Figure 3 | J versus ARI for Parkinsons and Dermatology, using the same two run tables. |
| Section 4.5 | Five-fold held-out Hungarian mapping is reported in the Step 3 and Step 5 study archives. The release provides +D outlier counts and Spearman correlations in results/tables/stability.csv and trigger counts in results/tables/mechanism.csv. |
| Section 4.8, Table 5, Figure 4 | `scripts/08_supervised_shap.py` trains a random forest (500 trees) on the diagnosis (5 × 5 repeated stratified CV) and surrogate random forests on the IFCM, k-means (seed 42) and AM-DE-IFCM (30 seeds) cluster labels, computes normalized mean \|SHAP\| profiles with TreeExplainer and compares them with the diagnosis profile (Spearman, top-5 overlap). Output: results/supervised_shap/. Figure 4 is drawn by `scripts/05_figures.py` from shap_profiles.csv. |
| Section 4.7, Table S1 | `scripts/07_parameter_sensitivity.py` reruns AM-DE-IFCM over w ∈ {3, 5, 10} × c ∈ {1.1, 1.22, 1.5} on all six datasets with the 30 study seeds (1620 runs) and tests J against fixed-F DE-IFCM (Wilcoxon, Holm over the nine settings per dataset). Archived output: results/parameter_sensitivity/runs.csv and summary.csv. Table 5 reports 100 × (DE_J_mean − J_mean) / DE_J_mean. |
| Section 4.8 (Parkinsons, subject-grouped) | `scripts/09_parkinsons_grouped.py` repeats the random-forest reference and surrogate fidelity with StratifiedGroupKFold over the 32 subject codes. Output: results/supervised_shap/parkinsons_subject_grouped.csv. |
| Section 4.9, Table 6 | `scripts/11_shade_comparison.py` runs SHADE-IFCM and L-SHADE-IFCM (src/clustering/shade_ifcm.py) and jSO-IFCM and L-SHADE-SR-IFCM (src/clustering/jso_ifcm.py), with and without IFCM refinement, on all six datasets and 30 seeds (720 runs). Outputs: results/shade/runs.csv, summary.csv (mean J, ARI, gap to IFCM, runs below IFCM) and tests.csv (16 Holm-adjusted Wilcoxon tests per dataset). |
| Section 4.10, Table S2 | `scripts/10_k_selection.py`: k = 2..8 for IFCM and k-means, silhouette and Xie–Beni selection. Outputs: results/k_selection/. |
| Section 4.10, Table S3 | `scripts/12_hesitation_flagging.py`: AUROC of hesitation and membership scores for mis-mapped patients. Output: results/hesitation/flagging.csv. |
| Section 4.10, Table S4 | `scripts/13_runtime.py`: median wall-clock seconds per run (five seeds, single thread). Outputs: results/runtime/ (machine.txt records the platform). |
| Section 4.6 | `scripts/06_sensitivity.py` rebuilds Heart Disease (Cleveland) and Dermatology with binary columns z-scored, reruns all 11 configurations over 30 seeds and repeats families A–D. Archived runs: results/sensitivity/runs_sensitivity.csv (990 runs; New-Thyroid is unchanged by this step and equals the primary runs); statistics and cluster occupancy in results/sensitivity/statistics/. `--stats-only` recomputes the statistics without rerunning. |

`python scripts/05_figures.py` writes Figures 1–4 (600 dpi PNG) to results/figures/ from the archived tables; pass `--runs`/`--windows` to draw them from a reproduced run.

Section 3.8 uses two-sided paired Wilcoxon signed ranks, normal approximation, zero_method=wilcox and matched-pairs rank-biserial effects. Each dataset has four separately Holm-adjusted families: A (16 external-metric tests), B (12 ablation tests), C (4 pre-refinement J tests), D (2 pre-refinement J tests against PSO-IFCM). Script 03 writes results/statistics/family_A.csv through family_D.csv. The signed difference in the files is b minus a.

The nine primary Friedman configurations are K-Means, FCM, IFCM, DE-IFCM, DE-IFCM-Refined, PSO-IFCM, PSO-IFCM-Refined, AM-DE-IFCM+D and AM-DE-IFCM+D-Refined. The within-dataset tests use seeds as blocks. Script 04 writes the across-dataset tests and ranks to results/tables/six_friedman.csv and six_ranks.csv. See results/VALIDATION.md for the comparison with manuscript-reported Family D values.

## License and citation

Software is licensed under the MIT License, copyright 2026 Umut Saray. Cite this software using CITATION.cff and acknowledge the UCI datasets under CC BY 4.0. [Data sources and attribution](data/README.md)
