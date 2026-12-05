# Data provenance

| Field | Value |
|---|---|
| Dataset | Predict Students' Dropout and Academic Success |
| Creators | Valentim Realinho, Mónica Vieira Martins, Jorge Machado, Luís Baptista (Instituto Politécnico de Portalegre) |
| Repository | UCI Machine Learning Repository, dataset id 697 |
| URL | https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success |
| DOI | https://doi.org/10.24432/C5MC89 |
| Version | Single published version (donated 12 December 2021) |
| Licence | Creative Commons Attribution 4.0 International (CC BY 4.0) - academic use and redistribution allowed with attribution |
| Related paper | Realinho, V. *et al.* (2022) 'Predicting student dropout and academic success', *Data*, 7(11), 146. https://doi.org/10.3390/data7110146 |

## File used: `raw/data.csv`
* Semicolon-separated, UTF-8 with byte-order mark, Windows (CRLF) line endings.
* 4,424 rows (one per student) × 37 columns (36 features + `Target`).
* Class counts: Graduate 2,209 · Dropout 1,421 · Enrolled 794.
* SHA-256: `3ef126de5cefff26eb11fbb4237f1a1401cb64b488e2f1d598c23cedeb4c45ae`

`src/data_utils.load_raw_data()` checks the shape and class counts every time it loads the file, and prints
whether the file is byte-identical to the one above. If `raw/data.csv` is deleted, it downloads the
official ZIP from UCI again.

The file is unchanged from the source. Column renaming happens in `src/data_utils.py` and every cleaning
step inside the pipelines in `src/features.py`, so the raw data stays as published.

## Files in `processed/`
`train_split.csv` (3,539 students) and `test_split.csv` (885 students) are the stratified 80/20 split
(seed 42) written by `src/data_utils.split_data()`, with the renamed columns plus the binary `dropout`
target. They are regenerated identically on every run and are included so the split can be inspected
without running any code. No cleaning is applied to them: all preprocessing is fitted inside the
model pipelines.
