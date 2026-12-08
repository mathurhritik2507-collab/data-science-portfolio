# Dataset provenance and reproducibility

**Source:** [NYC Open Data — NYPD Arrest Data (Year to Date)](https://data.cityofnewyork.us/d/uip8-fykc) (dataset ID: `uip8-fykc`). The SARD study used a **locally saved Jan–Jun 2026 extract** with 141,870 arrest records. Because the city updates its year-to-date dataset, downloading it again may not reproduce this exact historical snapshot.

## Records and target
- Raw extract: **141,870 rows**.
- Excluded: **864** null charge labels and **2,426** other charge-label values (V = 1,896; 9 = 426; I = 99; literal '(null)' = 5).
- Binary classification set: **138,580** rows; Misdemeanor **82,929**; Felony **55,651**.
- Target is the *existing administrative charge label*, **not** evidence of guilt or future criminal behavior.

## Features
Eight inputs: month, weekday, borough, arrest precinct, jurisdiction code, latitude, longitude, day of month. Charge codes, offense descriptions, label itself, record ID, and demographic attributes are not inputs. Removing demographic columns does **not** establish fairness.

## Split and limitations
Stratified random 80/20 split: **110,864** train and **27,716** test. The final parameter/threshold choice was made using internal validation *within* training, followed by a fit on outer training and one-time test evaluation. This is **not** future-date validation. Coordinates and arrest geography reflect enforcement patterns and may encode neighborhood biases.

## Data policy
No row-level or person-level arrest records are copied into this repository. The [aggregate_counts.csv](aggregate_counts.csv) contains only summary statistics and metrics from the study. For a reproduction attempt, independently obtain an appropriately licensed historical CSV extract from the official source and follow [the script](../code/reproduce_lightgbm.py).

The visualizations in [figures](../figures) are vector-rendered from the same audited aggregate values and recorded notebook metrics. No synthetic observations are used.
