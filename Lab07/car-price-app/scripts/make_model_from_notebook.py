"""Rebuild the Lab 6 'full' model from the coefficients printed in the notebook (T6a).

Used because the CSV was not available. Predictions equal the notebook model
(coefficients 4 d.p., intercept full precision). Run train_model.py to replace it
with a model trained on the real data.
"""
import json
import sys
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

sys.path.insert(0, str(Path(__file__).parent))
from pipeline_def import FEATURES, MODELS, REFERENCE_YEAR, build_pipeline  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "saved-model"
OUT.mkdir(exist_ok=True)

# Lab 6, Task 6a output. Order: Age, KM_k, CNG, City IVTEC, Civic, Corolla GLI, Cultus VXR, Mehran VXR
INTERCEPT = 14.498632355868164
COEF = [-0.6786, -0.0118, -0.1022, 5.212, 8.9331, 6.8303, 0.258, -2.9758]

# Initialise the pipeline structure with a tiny dummy fit, then overwrite the parameters.
dummy = pd.DataFrame({"Age": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                      "KM_k": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
                      "CNG": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
                      "Model": (MODELS * 2)[:10]})
pipe = build_pipeline().fit(dummy[FEATURES], np.arange(10, dtype=float))
pipe.named_steps["reg"].intercept_ = np.float64(INTERCEPT)
pipe.named_steps["reg"].coef_ = np.array(COEF)
joblib.dump(pipe, OUT / "model.joblib")

(OUT / "metrics.json").write_text(json.dumps(
    {"test_MAE_lakh": 1.243241, "test_RMSE_lakh": 1.830886, "test_R2": 0.897229,
     "n_train": 3062, "n_test": 766}, indent=2))

(OUT / "metadata.json").write_text(json.dumps({
    "name": "Lab06 multiple linear regression - used car price (lakh PKR)",
    "author": "Alishba Zakir (2024-SE-02)",
    "course": "CS-3105 Machine Learning Lab",
    "saved_on": str(date.today()),
    "source": "pakistan_used_cars_clean.csv (OLX Pakistan, cleaned)",
    "reference_year": REFERENCE_YEAR,
    "training_steps": "Lab06 Task 4-6: 6 models, Cash, 2005-2018, Petrol/CNG, 1-40 lakh, 1k-300k km; "
                      "Age=2020-Year; one-hot Model (drop first=Alto); LinearRegression; 80/20 split, random_state=42",
    "ads_per_model": {"Cultus VXR": 1107, "Alto": 971, "Corolla GLI": 724,
                      "Mehran VXR": 422, "Civic": 318, "City IVTEC": 286},
    "rebuilt_from_notebook_coefficients": True,
    "python_version": sys.version.split()[0],
    "sklearn_version": sklearn.__version__,
}, indent=2))

(OUT / "input_schema.json").write_text(json.dumps({
    "brand_model": {"type": "string", "allowed": MODELS},
    "year": {"type": "integer", "min": 2005, "max": 2018},
    "km": {"type": "integer", "unit": "km", "min": 1000, "max": 300000},
    "fuel": {"type": "string", "allowed": ["Petrol", "CNG"]},
}, indent=2))
print("saved to", OUT)
