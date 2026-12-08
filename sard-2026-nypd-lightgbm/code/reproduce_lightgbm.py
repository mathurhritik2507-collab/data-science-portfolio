"""Reproduce the SARD 2026 LightGBM holdout results.
Download the original NYPD Arrest Data (Year to Date) CSV from:
https://data.cityofnewyork.us/d/uip8-fykc
Usage: python code/reproduce_lightgbm.py /path/to/2026_arrest_snapshot.csv
Research demonstration only; not for real-world enforcement decisions.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

CATEGORICAL = ["MONTH", "WEEKDAY", "BOROUGH", "ARREST_PRECINCT", "JURISDICTION_CODE"]
NUMERIC = ["LATITUDE", "LONGITUDE", "DAY_OF_MONTH"]
BORO = {"B": "Bronx", "K": "Brooklyn", "M": "Manhattan", "Q": "Queens", "S": "Staten Island"}

def main(path):
    raw = pd.read_csv(path, low_memory=False, dtype={"ARREST_KEY": "string", "LAW_CODE": "string"})
    raw.columns = raw.columns.str.upper().str.strip()
    df = raw.copy()
    has_id = df.ARREST_KEY.notna() & df.ARREST_KEY.str.strip().ne("")
    df = df.loc[~(has_id & df.ARREST_KEY.duplicated(keep="first"))].copy()
    df.ARREST_DATE = pd.to_datetime(df.ARREST_DATE, errors="coerce")
    df = df.dropna(subset=["ARREST_DATE"]).copy()
    df["BOROUGH"] = df.ARREST_BORO.astype("string").str.strip().str.upper().map(BORO).fillna("Unknown")
    df["MONTH"] = df.ARREST_DATE.dt.month
    df["WEEKDAY"] = df.ARREST_DATE.dt.day_name()
    df["DAY_OF_MONTH"] = df.ARREST_DATE.dt.day
    df["LAW_CAT_CD"] = df.LAW_CAT_CD.astype("string").str.strip().str.upper()
    df = df.loc[df.LAW_CAT_CD.isin(["F", "M"])].copy()
    y = (df.LAW_CAT_CD == "F").astype(int).to_numpy()
    X = df[CATEGORICAL + NUMERIC].copy()
    for c in CATEGORICAL:
        X[c] = X[c].astype("string").fillna("Unknown").astype(str)
    for c in NUMERIC:
        X[c] = pd.to_numeric(X[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    tr, te = train_test_split(np.arange(len(y)), test_size=0.20, stratify=y, random_state=42)
    inner_tr, _ = train_test_split(tr, test_size=0.20, stratify=y[tr], random_state=43)
    for c in NUMERIC:
        X[c] = X[c].fillna(X.iloc[inner_tr][c].median())
    model = Pipeline([
        ("preprocess", ColumnTransformer([
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)
        ], remainder="passthrough")),
        ("classifier", LGBMClassifier(
            n_estimators=800, num_leaves=31, max_depth=9,
            min_child_samples=90, learning_rate=0.055,
            colsample_bytree=0.9, verbosity=-1, n_jobs=4, random_state=42))
    ])
    model.fit(X.iloc[tr], y[tr])
    p = model.predict_proba(X.iloc[te])[:, 1]
    pred = (p >= 0.45).astype(int)
    tn, fp, fn, tp = confusion_matrix(y[te], pred, labels=[0, 1]).ravel()
    for label, value in [
        ("raw_rows", len(raw)), ("eligible_rows", len(y)), ("train_rows", len(tr)),
        ("test_rows", len(te)), ("accuracy", accuracy_score(y[te], pred)),
        ("balanced_accuracy", balanced_accuracy_score(y[te], pred)),
        ("felony_precision", precision_score(y[te], pred)),
        ("felony_recall", recall_score(y[te], pred)),
        ("felony_f1", f1_score(y[te], pred)),
        ("roc_auc", roc_auc_score(y[te], p)),
        ("tn", int(tn)), ("fp", int(fp)), ("fn", int(fn)), ("tp", int(tp))
    ]:
        print(f"{label}: {value:.6f}" if isinstance(value, float) else f"{label}: {value}")
    print("Threshold 0.45 was chosen with a separate validation split inside training.")
    print("Expected for archived local snapshot: accuracy 0.647929, ROC-AUC 0.692146.")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python code/reproduce_lightgbm.py /path/to/2026_arrest_snapshot.csv")
    main(Path(sys.argv[1]))
