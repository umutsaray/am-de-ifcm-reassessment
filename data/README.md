# UCI source data

The UCI datasets are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cite the original datasets and credit their creators. The repository includes a transformation pipeline and derived benchmark measurements. Raw records are downloaded separately.

| Dataset | UCI credit | DOI | File in data/raw |
|---|---|---|---|
| Breast Cancer Wisconsin (Diagnostic) | Wolberg, Street and Mangasarian | [10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B) | wdbc.data |
| Chronic Kidney Disease | Rubini, Soundarapandian and Eswaran | [10.24432/C5G020](https://doi.org/10.24432/C5G020) | ckd.csv |
| Parkinsons | Little et al. | [10.24432/C59C74](https://doi.org/10.24432/C59C74) | parkinsons.data |
| Heart Disease (Cleveland) | Janosi, Steinbrunn, Pfisterer and Detrano | [10.24432/C52P4X](https://doi.org/10.24432/C52P4X) | processed.cleveland.data |
| New-Thyroid | Collection donated by Quinlan. Subset owned by Danny Coomans and donated by Stefan Aeberhard | [10.24432/C5D010](https://doi.org/10.24432/C5D010) | new-thyroid.data |
| Dermatology | Güvenir, Demiröz and İlter | [10.24432/C5FK5P](https://doi.org/10.24432/C5FK5P) | dermatology.data |

For manual transfer, use the UCI archive URLs in the SOURCES dictionary of scripts/00_download_data.py, extract the named member and retain its bytes and line endings. For CKD, save the official [data.csv](https://archive.ics.uci.edu/static/public/336/data.csv) as ckd.csv. On the offline machine place the files in data/raw and run the download script. It checks local hashes and skips network access for verified files. The preprocessing script independently checks all six hashes.

BCW drops the record ID. Parkinsons drops the recording name. CKD standardizes the 14 numeric fields after median imputation, applies modal imputation and full one-hot coding to the categorical fields, and retains 400 rows and 34 features. Cleveland removes incomplete ca/thal rows and maps num > 0 to 1. New-Thyroid standardizes five numeric features. Dermatology imputes median age and retains family history as binary. Per-column audits are generated during preprocessing.
