"""Prediction service for the saved strength model."""

from pathlib import Path
import json

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from common import Mix


app = FastAPI(title="MixTrial prediction API")

art = Path(__file__).resolve().parents[1] / "artifacts"
model = joblib.load(art / "strength_model.joblib")
info = json.loads((art / "model_info.json").read_text())
assert list(model.feature_names_in_) == info["features"]


@app.get("/health")
def health():
    return {"ready": True}


@app.get("/model-info")
def metadata():
    return info


@app.post("/predict")
def predict(m: Mix):
    """Return predicted compressive strength in MPa."""
    data = m.model_dump()
    outside = [
        name for name, value in data.items()
        if not info["minimum"][name] <= value <= info["maximum"][name]
    ]
    if outside:
        raise HTTPException(422, {"outside_training_range": outside})

    row = pd.DataFrame([data], columns=info["fields"]).astype(float)
    total = row.cement + row.slag + row.ash
    row["water_binder"] = row.water / total
    row["scm_share"] = (row.ash + row.slag) / total
    estimate = float(model.predict(row[info["features"]])[0])
    cv_mae = float(info["CV_MAE"][info["winner"]])
    return {
        "mpa": round(estimate, 3),
        "mpa_raw": estimate,
        "age_days": m.age,
        "version": info["version"],
        "training_cv_mae": round(cv_mae, 5),
        "training_cv_mae_raw": cv_mae,
        "unseen_age": m.age not in info["ages"],
        "use": "Lab planning only. A combination inside the column bounds may still be unfamiliar.",
    }
