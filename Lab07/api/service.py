"""Loads the saved model once and turns car details into an estimate."""
import json
import logging
from pathlib import Path

import joblib
import pandas as pd

log = logging.getLogger("car-api")

SAVED = Path(__file__).resolve().parent.parent / "saved-model"
TRAIN_YEARS = (2005, 2018)
TRAIN_KM = (1000, 300000)
FEW_ADS = 400  # fewer than this many training ads -> show a caution


class ModelService:
    def __init__(self, folder: Path = SAVED):
        self.pipeline = joblib.load(folder / "model.joblib")
        self.metadata = json.loads((folder / "metadata.json").read_text())
        self.metrics = json.loads((folder / "metrics.json").read_text())
        self.ref_year = self.metadata["reference_year"]
        self.mae = self.metrics["test_MAE_lakh"]
        self.counts = self.metadata["ads_per_model"]

    def options(self):
        return {
            "models": [
                {"name": n, "ads": c, "few_examples": c < FEW_ADS}
                for n, c in sorted(self.counts.items())
            ],
            "fuels": ["Petrol", "CNG"],
            "year": {"min": TRAIN_YEARS[0], "max": TRAIN_YEARS[1]},
            "km": {"min": TRAIN_KM[0], "max": TRAIN_KM[1]},
            "typical_error_lakh": round(self.mae, 2),
        }

    def predict(self, model: str, year: int, km: int, fuel: str):
        row = pd.DataFrame(
            {
                "Age": [self.ref_year - year],
                "KM_k": [km / 1000],
                "CNG": [1 if fuel == "CNG" else 0],
                "Model": [model],
            }
        )
        raw = float(self.pipeline.predict(row)[0])
        warnings = []
        if not TRAIN_YEARS[0] <= year <= TRAIN_YEARS[1]:
            warnings.append(f"Year {year} is outside the {TRAIN_YEARS[0]}-{TRAIN_YEARS[1]} cars the model learned from.")
        if not TRAIN_KM[0] <= km <= TRAIN_KM[1]:
            warnings.append(f"{km:,} km is outside the {TRAIN_KM[0]:,}-{TRAIN_KM[1]:,} km the model learned from.")
        if self.counts.get(model, 0) < FEW_ADS:
            warnings.append(f"Only {self.counts.get(model, 0)} {model} ads were used for training, so treat this as rougher.")
        if raw < 1:
            warnings.append("The straight-line model gave a very low or negative price; shown as 1 lakh minimum. Not reliable for this car.")
        est = max(raw, 1.0)
        low, high = max(est - self.mae, 0.0), est + self.mae
        log.info("predict model=%s year=%s km=%s fuel=%s -> %.2f lakh", model, year, km, fuel, est)
        return {
            "estimate_lakh": round(est, 2),
            "estimate_pkr": int(round(est * 100_000, -3)),
            "range_lakh": [round(low, 2), round(high, 2)],
            "currency": "PKR",
            "warning": " ".join(warnings) or None,
        }
