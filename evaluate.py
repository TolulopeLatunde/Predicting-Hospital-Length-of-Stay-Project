"""Reproducible regression benchmark; synthetic data by default."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

NUM = ["hematocrit", "neutrophils", "sodium", "glucose", "bloodureanitro", "creatinine", "bmi", "pulse", "respiration"]
CAT = ["gender", "asthma"]
TARGET = "lengthofstay"

def synthetic(n=600):
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(rng.normal(size=(n, len(NUM))), columns=NUM)
    frame["gender"] = rng.choice(["M", "F"], n)
    frame["asthma"] = rng.choice(["Y", "N"], n)
    frame[TARGET] = np.maximum(1, 6 + 2*frame["glucose"] + rng.normal(size=n))
    return frame

def evaluate(frame):
    x = frame[NUM+CAT].copy()
    y = pd.to_numeric(frame[TARGET], errors="raise")
    if not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("Target must be finite and non-negative")
    xtr, xte, ytr, yte = train_test_split(x, y, test_size=.2, random_state=42)
    models = {"median": DummyRegressor(strategy="median"), "random_forest": RandomForestRegressor(n_estimators=80, min_samples_leaf=5, random_state=42, n_jobs=1)}
    def pipeline(model):
        prep = ColumnTransformer([("numeric", SimpleImputer(strategy="median"), NUM), ("category", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")), CAT)])
        return make_pipeline(prep, model)
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    scores = {name: float(-cross_val_score(pipeline(model), xtr, ytr, cv=cv, scoring="neg_mean_absolute_error").mean()) for name, model in models.items()}
    selected = min(scores, key=scores.get)
    fitted = pipeline(models[selected]).fit(xtr, ytr)
    pred = fitted.predict(xte)
    baseline = pipeline(DummyRegressor(strategy="median")).fit(xtr, ytr).predict(xte)
    report = {"selected_model": selected, "cv_mae": scores, "holdout_mae": float(mean_absolute_error(yte,pred)), "holdout_rmse": float(np.sqrt(mean_squared_error(yte,pred))), "holdout_r2": float(r2_score(yte,pred)), "baseline_holdout_mae": float(mean_absolute_error(yte,baseline)), "test_rows": len(yte)}
    results = pd.DataFrame({"actual": yte.to_numpy(), "predicted": pred, "residual": yte.to_numpy()-pred})
    return report, results

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path)
    p.add_argument("--output", type=Path, default=Path("evaluation"))
    args = p.parse_args()
    report, results = evaluate(pd.read_csv(args.csv) if args.csv else synthetic())
    report["data_mode"] = "user_supplied" if args.csv else "synthetic"
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"metrics.json").write_text(json.dumps(report, indent=2))
    results.to_csv(args.output/"predictions.csv", index=False)
    print(json.dumps(report, indent=2))
