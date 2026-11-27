# Water Potability Predictor

Machine learning project that predicts whether a water sample is labeled
**potable** in the Kaggle Water Potability dataset, using nine water-quality
measurements. It includes the full analysis notebook, a Streamlit web app and a
FastAPI service.

> **Disclaimer:** The model learns the labels in this dataset. It is **not** a
> water-safety test and must not be used to decide whether water is safe to drink.

## Results

| Metric (test set) | Score | 95% interval |
|---|---|---|
| Accuracy | 0.646 | 0.611 - 0.681 |
| Balanced accuracy | 0.610 | 0.574 - 0.646 |
| ROC-AUC | 0.661 | 0.618 - 0.703 |

Majority-class baseline accuracy is 0.610, so the improvement is small. The classes
overlap heavily and no single feature separates them (all correlations with the
target are near zero).

## Approach

- **Data:** 3,276 samples, 9 features, 61% not potable / 39% potable.
- **Cleaning:** one `ph = 0` reading treated as missing. Missing values
  (Sulfate, ph, Trihalomethanes) filled with the training median inside the
  pipeline, so there is no data leakage.
- **Models compared** with 5-fold stratified CV repeated 3 times: Dummy, Logistic
  Regression, Random Forest, tuned Random Forest, HistGradientBoosting, Extra Trees.
- **Final model:** Extra Trees (best CV ROC-AUC, about 0.70).
- **Threshold:** 0.425, chosen on out-of-fold training predictions to keep
  accuracy near 0.67 while still finding about half of the potable samples.
- **Test set:** 20% held out, used once at the end.

## Project structure

| File | Purpose |
|---|---|
| `water_potability_final.ipynb` | Full analysis, model comparison and evaluation |
| `water_potability.csv` | Dataset |
| `water_model.joblib` | Saved model, threshold, feature list and medians |
| `predictor.py` | Shared `predict()` function |
| `streamlit_app.py` | Web app |
| `api.py` | FastAPI service |

## Run locally

```bash
pip install -r requirements.txt

# Web app
streamlit run streamlit_app.py

# API (docs at http://127.0.0.1:8000/docs)
uvicorn api:app --reload
```

Example API call:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"ph": 7.0, "Hardness": 196, "Solids": 21000, "Chloramines": 7.1,
       "Sulfate": 333, "Conductivity": 426, "Organic_carbon": 14,
       "Trihalomethanes": 66, "Turbidity": 4}'
```

Any measurement can be left out (`null`). It is filled with the training median.

## Tech stack

Python, pandas, NumPy, scikit-learn, Streamlit, FastAPI, Uvicorn

## Limitations

- About 65% accuracy, only slightly above the 61% baseline.
- The model reflects dataset labels, not real-world water safety.
- `water_model.joblib` needs the same scikit-learn version as in `requirements.txt`.

## Data source

Water Potability dataset from Kaggle.
