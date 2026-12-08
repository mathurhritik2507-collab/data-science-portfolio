# Assessing the Predictive Value of Temporal and Geographic Features in NYPD Arrest Classification

**SARD 2026 · Abstract A-16 · CS667 Team 5 · Pace University**

**Hritik Mathur** · **Eric Chisala** · Faculty Advisor **Dr. Krishna Bathula**  
*Seidenberg School of Computer Science and Information Systems, Pace University*

> **The question:** How much can we learn about a recorded NYPD arrest's *felony or misdemeanor label* using time and location alone—without including the charge codes that reveal the answer?

<img src="figures/research_overview.svg" alt="Study dashboard: 141,870 raw records, 138,580 eligible records, 64.79 percent LightGBM accuracy, ROC AUC 0.692" width="980"/>

**Explore:** [EDA charts](#exploratory-data-analysis) · [Method](#research-workflow) · [Model results](#model-evaluation) · [Detailed report](report/technical_report.md) · [Reproduce the model](#reproduce-the-study)

---

## Research in 30 seconds

We studied **141,870 recorded NYPD arrests** in a saved January–June 2026 extract. After excluding **864 missing charge labels** and **2,426 records with other charge categories**, the binary modeling dataset contained **138,580 records**: **82,929 misdemeanors** and **55,651 felonies**.

Our final **LightGBM** model uses eight time-and-location predictors. On **27,716 untouched test records**, it achieved **64.79% accuracy**, **0.692 ROC-AUC**, and **0.542 felony F1**. The predictive signal is real but **modest**; these results are not suitable for operational policing.

## Exploratory data analysis

The graphs below represent **actual aggregate values from the original study extract**, not simulated arrest records. Monthly, borough and offense totals use all 141,870 rows; felony/misdemeanor class shares use the filtered subset of 138,580.

### 1. Class balance

<img src="figures/charge_distribution.svg" alt="Misdemeanor 82929 and felony 55651 class distribution" width="850"/>

*Figure 1. Misdemeanor labels account for 59.84% of the eligible records; felony labels account for 40.16%.*

### 2. Month-by-month patterns

<img src="figures/monthly_arrests.svg" alt="Monthly recorded arrest totals from January to June 2026" width="850"/>

*Figure 2. April recorded 25,129 arrests and May 25,128. The near tie is important: monthly totals should not be presented as a strong seasonal trend.*

### 3. Borough patterns

<img src="figures/borough_totals.svg" alt="Recorded arrest counts for five NYC boroughs" width="850"/>

*Figure 3. Brooklyn accounted for 42,877 arrest records—the largest borough total. These are recorded counts, **not** population-adjusted crime rates.*

### 4. Leading offense categories

<img src="figures/leading_offenses.svg" alt="Recorded top offense category counts" width="850"/>

*Figure 4. Assault 3 and Related Offenses was the largest recorded group (20,106). These charge-related fields were used only for descriptive analysis and **never supplied to the classifier**.*

### 5. Borough-by-month pattern

<img src="figures/borough_month_heatmap.svg" alt="Heatmap of recorded arrests by borough and month" width="850"/>

*Figure 5. The heatmap summarizes geographic differences across the six-month period. It is descriptive and does not establish causes or policing effectiveness.*

## Research workflow

<img src="figures/workflow.svg" alt="Data source, label filtering, eight contextual features, train and test split, inner validation, final evaluation" width="850"/>

*Figure 6. The original stratified **80/20 split** preserved class proportions: **110,864 training** and **27,716 test** records. Configuration and threshold were chosen using validation data within training.*

**Inputs:** month, weekday, borough, arrest precinct, jurisdiction code, latitude, longitude and day of month.  
**Excluded to prevent label leakage:** law code, offense description, other charge-defining variables and the target label itself. Demographic features were also excluded to keep this study focused on contextual predictors; their exclusion does **not** prove fairness.

**Why LightGBM?** Gradient-boosted trees capture nonlinear relationships in structured tabular data. The selected configuration used **800 trees**, **31 leaves**, maximum depth **9**, learning rate **0.055**, and a validation-selected felony probability threshold of **0.45**.

## Model evaluation

| Held-out metric | Majority-class baseline | LightGBM |
|:--|--:|--:|
| Accuracy | 59.84% | **64.79%** |
| ROC-AUC | 0.500 | **0.692** |
| Felony recall | 0.00% | **51.97%** |
| Felony F1-score | 0.000 | **0.542** |
| Balanced accuracy | 50.00% | **62.68%** |

### How the threshold was selected

<img src="figures/threshold_validation.svg" alt="Validation accuracy and felony F1 versus probability decision threshold" width="850"/>

*Figure 7. A threshold of **0.45** maximized the specified validation accuracy objective while maintaining validation felony F1 of at least **0.54**. The held-out test set did not select this threshold.*

### What did the model get wrong?

<img src="figures/confusion_matrix.svg" alt="Confusion matrix for LightGBM: TN 12174 FP 4412 FN 5346 TP 5784" width="850"/>

*Figure 8. Of 11,130 actual felony-labeled test records, **5,784 were correctly identified** and **5,346 were missed**. The model also incorrectly classified **4,412 misdemeanors** as felonies. Accuracy alone hides these errors.*

### Which contextual inputs mattered?

<img src="figures/feature_importance.svg" alt="Permutation importance ranked by change in ROC-AUC on shuffled features" width="850"/>

*Figure 9. Longitude, jurisdiction code, and latitude showed the largest recorded permutation-importance values. Importance measures a model dependency, **not a causal effect** of geography.*

## Key interpretation

The final model improves accuracy by **4.95 percentage points** over always predicting misdemeanor, but its **ROC-AUC of 0.692** shows only moderate separation of the two classes. A previous class-balanced Random Forest detected more felony-labeled records; the final LightGBM trades some felony recall for improved overall accuracy and fewer false-positive felony predictions. See the [full technical reconciliation and limitations](report/technical_report.md).

**Important limitation:** This is **retrospective classification of already recorded arrest labels**, not future-crime forecasting or a measure of guilt. Arrest datasets may reflect enforcement practices, reporting choices, and geographically patterned biases. Do **not** use this model to guide decisions about people or neighborhoods.

## Reproduce the study

This repository intentionally **does not redistribute row-level arrest data**. Download a historical copy of [NYPD Arrest Data (Year to Date)](https://data.cityofnewyork.us/d/uip8-fykc) from NYC Open Data. The city's live year-to-date dataset may have changed since the archived January–June extract, so a new download may produce different results.

```bash
pip install -r requirements.txt
python code/reproduce_lightgbm.py "NYPD_Arrest_Data_(Year_to_Date)_20261019.csv"
```

**Files to explore:**

| Resource | What it contains |
|:--|:--|
| [Complete research report](report/technical_report.md) | Research question, prior literature, full methodology, evaluation, limitations and references |
| [Python reproduction script](code/reproduce_lightgbm.py) | Final LightGBM evaluation using the archived dataset |
| [Jupyter notebook starter](notebooks/reproduce_study.ipynb) | Notebook entry point for running the reproduction script |
| [Aggregate dataset summary](data/aggregate_counts.csv) | Verified non-person-level EDA counts and final metrics |
| [Dataset provenance](data/README.md) | Source, 3,290 excluded records, feature policy and caveats |
| [Figure collection](figures/) | Nine vector charts/diagrams suitable for zooming |

The **full SARD poster** is exhibited by the authors at the event; the research report and figures are available here for visitors to explore.

## Future work

Evaluate a **later-date holdout**, inspect errors across geographic groups, test probability calibration, and audit whether observed spatial patterns depend on enforcement or reporting practices. Model accuracy alone is not a justification for deployment.

## References

1. Lum, K., & Isaac, W. (2016). “To Predict and Serve?” *Significance*, 13(5), 14–19. [DOI](https://doi.org/10.1111/j.1740-9713.2016.00960.x).
2. Ensign, D., et al. (2018). “Runaway Feedback Loops in Predictive Policing.” *Proceedings of Machine Learning Research*, 81, 160–171. [Publication](https://proceedings.mlr.press/v81/ensign18a.html).
3. Ke, G., et al. (2017). “LightGBM: A Highly Efficient Gradient Boosting Decision Tree.” *NeurIPS 2017*. [Paper](https://papers.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html).
4. [NYPD Arrest Data (Year to Date)](https://data.cityofnewyork.us/d/uip8-fykc). NYC Open Data (dataset uip8-fykc).

---

### Research team and contact

**Hritik Mathur** — hm80478n@pace.edu  
**Eric Chisala** — ec90706p@pace.edu  
**Faculty Advisor: Dr. Krishna Bathula** — kbathula@pace.edu

*CS667 · Seidenberg School of Computer Science and Information Systems · Pace University · SARD 2026*

