# Release validation

| Check | Outcome |
|---|---|
| Isolated Python environment, six shape tests, three fixed-F trajectory tests and archived budget audit | 10 passed |
| Imported checkpoint rows compared to source at float round-trip precision, including every numeric field | 1,350 rows, zero numeric discrepancies |
| Imported adaptive window rows | 13,680 rows, exact values |
| Holm-significant tests, original three datasets | A 4/48, B 4/36, C 6/12 |
| Holm-significant tests, added three datasets | A 12/48, B 4/36, C 8/12 |
| Public source feature matrices, compared to analysis inputs | Six of six identical |
| Independent rerun sample | Three different datasets, configurations and seeds. Random selection seed 20261221. Every final objective and complete integer label array matched the archived run exactly |

| Dataset | Configuration | Seed | Exact final objective |
|---|---|---:|---:|
| Breast Cancer Wisconsin | AM-DE-IFCM+H | 15 | 8178.946753885685 |
| Dermatology | AM-DE-IFCM | 7 | 2223.4497554493773 |
| Heart Disease (Cleveland) | DE-IFCM | 4 | 1441.9235570903552 |

The budget audit also checks the historical baseline archive (1,440 optimizer runs across all six datasets). The full 1,350-run experiment was not repeated for release packaging.

## Family D and manuscript mapping

Each of the 12 contrasts uses 30 matched seeds. Both Holm-adjusted contrasts are significant on every dataset at 0.05. For AM-DE-IFCM versus PSO-IFCM, the direction of the mean J difference agrees on all six datasets. The following comparison preserves the numerical discrepancies with the first manuscript draft. These were traced to a transcription error in that draft; the submitted manuscript reports the reproduced values below (Breast Cancer 2.1e-4, CKD 2.2e-5, Parkinsons 8.2e-3).

| Dataset | AM mean J relative to PSO | Reproduced Holm p | Manuscript Holm p | Numerical agreement |
|---|---|---:|---:|---|
| Breast Cancer Wisconsin | higher | 0.000205153 | 0.000071 | differs |
| Chronic Kidney Disease (corrected) | lower | 0.0000216302 | <0.00001 | exceeds reported bound |
| Parkinsons | higher | 0.00821674 | 0.0071 | differs |
| Heart Disease (Cleveland) | lower | 0.00000346880 | <0.00001 | within bound |
| New-Thyroid | higher | 0.00000470684 | <0.0001 | within bound |
| Dermatology | lower | 0.00000575720 | <0.00001 | within bound |

The primary across-dataset Friedman p-values (6 blocks, 9 configurations) are 0.433470 for accuracy and 0.365823 for ARI. These round to 0.43 and 0.37. The complete unrounded Family D outputs include both adaptive methods and are in results/statistics/family_D.csv.

## Independent check (Claude, separate environment)

- Python 3.12 with the pinned requirements; pytest 10/10 passed. The three added datasets were rebuilt from UCI files with matching SHA-256 values; the original three used the archived working matrices (the UCI host was not reachable from this environment).
- Five further runs not used above were re-executed and matched `runs_all.csv` with zero difference in accuracy, ARI, NMI, J, final F and override counts: Dermatology/PSO-IFCM/3, New-Thyroid/AM-DE-IFCM+D/11, Heart Disease (Cleveland)/AM-DE-IFCM+D-Refined/20, Breast Cancer Wisconsin/AM-DE-IFCM/5, Parkinsons/AM-DE-IFCM+H/21.
- `scripts/03_statistics.py` output was byte-identical to `results/statistics/`. Tables 3 and 4 and every Family A/B/C/D value quoted in the manuscript were checked against these files.
- `scripts/05_figures.py` reproduces Figures 1–3 from the archived tables.
- `scripts/06_sensitivity.py` reproduces the independent preprocessing sensitivity replication of Section 4.6 run for run (spot checks on five runs agree to within 4e-13 in J); the archived 990 runs are in `results/sensitivity/`.

## Parameter sensitivity of the success-rate rule (v1.1.0)

`scripts/07_parameter_sensitivity.py` was run with 30 seeds on all six datasets (1620 runs, all with exactly 5000 evaluations). The default setting (w = 5, c = 1.22) reproduced the archived AM-DE-IFCM objective values of `runs_all.csv` to within 3e-12. All 54 setting-dataset combinations lowered mean J relative to fixed-F DE-IFCM; 53 were significant after Holm correction (exception: w = 10, c = 1.1 on Dermatology, p_Holm = 0.054).

## Supervised reference and SHAP (v1.2.0)

`scripts/08_supervised_shap.py` recomputes the IFCM, k-means and AM-DE-IFCM cluster labels with `src.runner`; every AM-DE-IFCM run is asserted to reproduce the archived pre-refinement objective (tolerance 1e-6) before its labels are explained. Random forests use fixed random_state, so the outputs in results/supervised_shap/ are deterministic for the pinned package versions.

## Reviewer-style checks (v1.3.0)

- **Full rerun of the archived baselines.** All 630 runs of the seven original configurations on Breast Cancer Wisconsin, Chronic Kidney Disease (corrected) and Parkinsons were repeated with `scripts/02_run_experiments.py` (output in `results/rerun_original/runs_all.csv`). Against `results/reference_baselines.csv`: maximum absolute difference 1.1e-16 in accuracy, 6.6e-17 in ARI, 8.3e-17 in NMI; maximum relative difference in the final objective 9.4e-16. The Parkinsons raw file was obtained from the official UCI archive and matched its SHA-256 in `data/SHA256SUMS`.
- **SHADE / L-SHADE** (`scripts/11_shade_comparison.py`): 720 result rows (360 runs, each with and without refinement); every run used exactly 5000 objective evaluations (asserted in the class and in `tests/test_budget.py`). Gaps to IFCM are computed per seed against the archived IFCM run of the same seed.
- **Parkinsons subject grouping** (`scripts/09_parkinsons_grouped.py`): 32 subject codes, each with a single diagnosis; the label vector of the processed matrix equals the raw `status` column row by row (asserted).
- **Hesitation flagging** (`scripts/12_hesitation_flagging.py`): labels recomputed from the stored centres are asserted to equal the algorithm's labels before scores are computed.
- **Run time** (`scripts/13_runtime.py`): single-threaded on an Intel Xeon 2.3 GHz cloud container (results/runtime/machine.txt); indicative only.
- `pytest`: 12 passed (adds two SHADE budget tests).

## jSO and success-rate L-SHADE (v1.3.1)

- `src/clustering/jso_ifcm.py` adds jSO-IFCM and L-SHADE-SR-IFCM; `scripts/11_shade_comparison.py --algorithms jSO-IFCM L-SHADE-SR-IFCM` appended their 360 runs (720 rows) to `results/shade/runs.csv`. The 720 SHADE/L-SHADE rows of v1.3.0 are unchanged (exact equality checked).
- The Holm family in `tests.csv` now has 16 tests per dataset (was 8), so Holm-adjusted p values of the earlier SHADE comparisons are larger than in v1.3.0; the manuscript reports the 16-test values.
- `scripts/13_runtime.py --configs jSO-IFCM L-SHADE-SR-IFCM` appended run times measured on the same machine; earlier rows are unchanged.
- `pytest`: 13 passed.
