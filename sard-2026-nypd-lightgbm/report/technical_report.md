# Assessing the Predictive Value of Temporal and Geographic Features in NYPD Arrest Classification

**SARD 2026 / CS667 research report — Team 5**  
**Researchers:** Hritik Mathur and Eric Chisala  
**Faculty advisor:** Dr. Krishna Bathula  
**Institution:** Seidenberg School of Computer Science and Information Systems, Pace University  
**Data interval:** January–June 2026

> This is a student research demonstration using historical NYPD arrest records. The model is not a risk score, a measure of guilt, a crime-rate estimator, or a tool suitable for deployment in law enforcement.

## Research question and contribution

How much predictive information about an arrest's existing administrative felony-versus-misdemeanor label can be extracted from **when and where** the arrest was recorded, without using charge-defining fields?

Our contribution is a leakage-conscious classification experiment combining (i) an auditable data preparation process, (ii) eight non-charge contextual predictors, (iii) LightGBM gradient-boosted decision trees with an internal validation-selected probability threshold, and (iv) multi-metric evaluation against a majority-class baseline. This design tests the information content of contextual variables, not individual guilt or prospective criminal behavior.

## Related literature and research gap

Lum and Isaac (2016) caution against treating historical enforcement records as unbiased measurements of criminal activity. Ensign et al. (2018) study how predictive policing systems can amplify feedback loops. LightGBM (Ke et al., 2017) offers an efficient gradient-boosted tree method, but predictive performance alone does not resolve the validity or fairness concerns in arrest data. Our project examines a deliberately restricted feature set and reports its limits rather than proposing an operational policing system.

## Dataset and preparation

**Public source:** [NYC Open Data, NYPD Arrest Data (Year to Date)](https://data.cityofnewyork.us/d/uip8-fykc), dataset ID `uip8-fykc`. The locally analyzed extract covers January 1 through June 30, 2026, with **141,870 records and 19 original columns**. A preliminary audit found no duplicated nonblank arrest IDs. Of **141,870** raw records, **864** have missing `LAW_CAT_CD` and **2,426** have non-F/M label values: `V` (1,896), `9` (426), `I` (99), and the literal `(null)` (5). Thus **3,290** records were excluded, leaving **138,580** for binary classification: felony (`F`, **55,651**) and misdemeanor (`M`, **82,929**). The label `9` is retained as a literal code in this count, not interpreted as felony or misdemeanor.

Target `y=1` means the *existing recorded classification* is felony; `y=0` means misdemeanor. The eight predictors are **month, weekday, borough, arrest precinct, jurisdiction code, latitude, longitude, and day of month**. Categorical features are one-hot encoded; missing numeric values are median-imputed using the internal training partition. We exclude `LAW_CAT_CD` itself; charge code and offense fields (`LAW_CODE`, `PD_CD`, `PD_DESC`, `KY_CD`, `OFNS_DESC`); arrest ID; and demographic fields (age, race, sex). Exclusion of demographic columns is not evidence of fairness.

**Data splits:** stratified random holdout with **110,864 training** and **27,716 test** records (80/20; random state 42). A stratified 20% subset of the training data (about **22,173** records) was reserved for internal model and decision-threshold selection. The final LightGBM fit used the full outer training split; the test set was held out for reporting. This is a retrospective **random**, not a later-date holdout, evaluation.

## Descriptive observations

For all 141,870 records, the highest monthly total was **April: 25,129**, followed by **May: 25,128**; **Brooklyn: 42,877** was the largest borough total (~30.2% of records). The most common recorded offense grouping was **Assault 3 & Related Offenses: 20,106**. These are counts of recorded arrests, *not* population-normalized crime rates or evidence about the incidence of unreported offenses.

## Model design, training, and decision rule

We use `LGBMClassifier`, a sequential ensemble of gradient-boosted decision trees. The notebook evaluates six parameter families and probability thresholds on the internal validation split, selecting the configuration that maximizes validation accuracy **subject to felony F1 >= 0.54**. Selected configuration: **800 trees**, **31 leaves**, **maximum depth 9**, **minimum leaf samples 90**, **learning rate 0.055**, and **column sampling 0.9**. The selected felony probability decision threshold is **0.45** (predict felony if `P(F) >= 0.45`).

The model was refitted on the full outer training data after model and threshold selection. Metrics below are from the same untouched outer test set. For reproducibility, the experiment used a 42 random seed for the outer split and a 43 seed for the inner split.

## Held-out results (27,716 records)

| Metric | Majority-class baseline | Tuned LightGBM |
|---|---:|---:|
| Accuracy | 59.84% | **64.79%** |
| Felony precision | 0% | **56.73%** |
| Felony recall | 0% | **51.97%** |
| Felony F1 | 0.000 | **0.542** |
| ROC-AUC | 0.500 | **0.692** |
| Balanced accuracy | 0.500 | **0.627** |

**Confusion matrix** (actual rows × predicted columns, misdemeanor then felony):  
- Actual misdemeanor → predicted misdemeanor **12,174** (true negative); predicted felony **4,412** (false positive).  
- Actual felony → predicted misdemeanor **5,346** (false negative); predicted felony **5,784** (true positive).  

The model improves **overall accuracy by 4.95 percentage points** over always predicting misdemeanor; its AUC indicates **moderate**, not strong, ranking information. At the chosen threshold it fails to identify about 48% of felony-labeled records and falsely labels 4,412 misdemeanor records as felonies. Its train accuracy (**68.83%**) exceeds test accuracy (**64.79%**), indicating a measurable generalization gap.

## Reconciliation with the previously approved SARD abstract

The approved abstract described a **class-balanced Random Forest** on **five contextual predictors**, using a 0.50 decision threshold. On the same stratified 80/20 split, its held-out test accuracy was **53.94%**, felony recall **78.58%**, felony F1 **0.5781**, and ROC-AUC **0.6174**. The final poster reports the subsequently evaluated **LightGBM**, adding latitude, longitude, and day of month (eight predictors total), with 800 boosting trees, 31 leaves, depth 9, learning rate 0.055, and a **0.45 threshold selected within the training data** subject to validation felony F1 >= 0.54.

The final LightGBM's held-out test accuracy is **64.79%**, ROC-AUC **0.6921**, felony F1 **0.5424**, and felony recall **51.97%**. Compared with the Random Forest, LightGBM makes fewer felony predictions: false positives fall from **10,381** to **4,412**, whereas missed felony records (false negatives) increase from **2,384** to **5,346**. Thus the drop in felony recall is an explicit **precision–recall and model-selection tradeoff**, not a discrepancy in data size or a claim that the advanced model is uniformly superior. All reported final figures match the saved, executed advanced-model notebook, and there was no change to the outer held-out test set.

## Interpretation, risks, and limitations

The model's predictive value is limited. Counts may depend on policing practices, reporting policies, geography, and unobserved mechanisms. A random train/test split from the same six-month period is susceptible to shared temporal/geographic patterns and does **not** establish performance on future periods, other jurisdictions, or different enforcement regimes. Latitude and precinct may proxy for sensitive neighborhood attributes even when demographics are excluded. Neither causal claims nor fairness conclusions follow from these metrics.

This project studies **classification of already recorded charge labels**, not prediction of future arrests, guilt, or crime. **Do not use this demonstration to make enforcement decisions.** All reported numbers are retrospective test outcomes from the saved project notebook.

## Future research

1. Evaluate out-of-time generalization (train on earlier months, test on later dates) and repeat over more years.
2. Examine threshold calibration and precision-recall costs rather than optimizing a single headline metric.
3. Audit subgroup and geographic error disparities, data missingness, and data collection biases with appropriate oversight.
4. Compare feature ablations and evaluate whether spatial resolution changes robustness.

## Reproducibility

Data source and access: [NYPD Arrest Data (Year to Date)](https://data.cityofnewyork.us/d/uip8-fykc). Original research implementation: Python notebook `NYPD_Advanced_Executed_Notebook.ipynb`; libraries include pandas, NumPy, scikit-learn, LightGBM and Matplotlib. The notebook and the original dataset extract are maintained by the student authors and can be provided to faculty for reproduction. No person-level arrest data is redistributed here.

## Scholarly references

1. Lum, K., & Isaac, W. (2016). "To Predict and Serve?" *Significance*, 13(5), 14–19. [DOI](https://doi.org/10.1111/j.1740-9713.2016.00960.x).
2. Ensign, D., Friedler, S. A., Neville, S., Scheidegger, C., & Venkatasubramanian, S. (2018). "Runaway Feedback Loops in Predictive Policing." *Proceedings of Machine Learning Research*, 81, 160–171. [Paper](https://proceedings.mlr.press/v81/ensign18a.html).
3. Ke, G., et al. (2017). "LightGBM: A Highly Efficient Gradient Boosting Decision Tree." *Advances in Neural Information Processing Systems*, 30. [Paper](https://papers.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html).

**Contact:** hm80478n@pace.edu • ec90706p@pace.edu • kbathula@pace.edu
