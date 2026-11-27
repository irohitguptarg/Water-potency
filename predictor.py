from pathlib import Path
import joblib
import numpy as np
import pandas as pd

bundle = joblib.load(Path(__file__).parent / "water_model.joblib")

model = bundle["model"]
THRESHOLD = bundle["threshold"]
FEATURES = bundle["features"]
MEDIANS = bundle["medians"]


def predict(sample):
    row = pd.DataFrame([sample]).reindex(columns=FEATURES).astype(float)
    if row.at[0, "ph"] == 0:
        row.at[0, "ph"] = np.nan

    prob = float(model.predict_proba(row)[0, 1])
    potable = prob >= THRESHOLD
    return {"potable": potable,"label": "Potable" if potable else "Not potable",
        "probability": round(prob, 3),"threshold": THRESHOLD,}
