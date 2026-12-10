"""Retrain the Lab 6 model from the real CSV and save it with joblib.

Usage:  python scripts/train_model.py path/to/pakistan_used_cars_clean.csv
Reproduces Lab 6 Tasks 4-6 (same filters, random_state=42, 80/20 split).
"""
import json
import sys
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent))
from pipeline_def import FEATURES, REFERENCE_YEAR, build_pipeline  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "saved-model"
LAB_MODELS = ["Mehran VXR", "Alto", "Cultus VXR", "City IVTEC", "Civic VTi Oriel Prosmatec", "Corolla GLI"]


def main(csv_path: str) -> None:
    df = pd.read_csv(csv_path)
    cars = df[
        df["Model"].isin(LAB_MODELS)
        & (df["Transaction Type"] == "Cash")
        & df["Year"].between(2005, 2018)
        & df["Fuel"].isin(["Petrol", "CNG"])
        & df["Price_lakh"].between(1, 40)
        & df["KMs Driven"].between(1000, 300000)
    ].copy()
    cars["Model"] = cars["Model"].replace("Civic VTi Oriel Prosmatec", "Civic")
    cars["KM_k"] = cars["KMs Driven"] / 1000
    cars["CNG"] = (cars["Fuel"] == "CNG").astype(int)
    cars["Age"] = REFERENCE_YEAR - cars["Year"]

    X, y = cars[FEATURES], cars["Price_lakh"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    pipe = build_pipeline().fit(X_tr, y_tr)
    pred = pipe.predict(X_te)
    metrics = {
        "test_MAE_lakh": float(mean_absolute_error(y_te, pred)),
        "test_RMSE_lakh": float(np.sqrt(mean_squared_error(y_te, pred))),
        "test_R2": float(r2_score(y_te, pred)),
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
    }
    counts = cars["Model"].value_counts().to_dict()

    OUT.mkdir(exist_ok=True)
    joblib.dump(pipe, OUT / "model.joblib")
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    meta = json.loads((OUT / "metadata.json").read_text()) if (OUT / "metadata.json").exists() else {}
    meta.update({"saved_on": str(date.today()), "source": "pakistan_used_cars_clean.csv",
                 "ads_per_model": counts, "rebuilt_from_notebook_coefficients": False,
                 "sklearn_version": sklearn.__version__})
    (OUT / "metadata.json").write_text(json.dumps(meta, indent=2))
    print("Saved model to", OUT, metrics)


if __name__ == "__main__":
    main(sys.argv[1])
