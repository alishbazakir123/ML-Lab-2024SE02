# Used Car Price Estimator

**CS-3105 Machine Learning Lab · Lab 07: Making a Model Usable**
Name: Alishba Zakir · Roll No: 2024-SE-02 · Lab Instructor: Engr. Muhammad Awais

| | |
|---|---|
| **Live URL** | https://used-car-price-estimator-vercel-mtf.vercel.app/ |
| **GitHub code** | https://github.com/alishbazakir123/used-car-price-estimator-vercel |
| **API docs** | https://used-car-price-estimator-vercel-mtf.vercel.app/docs |

## What this project does
It takes the model trained in **Lab 06** (multiple linear regression on OLX Pakistan used-car ads) and makes it usable:

1. **Save** the trained model with `joblib` (`saved-model/model.joblib`) plus notes (`metadata.json`, `input_schema.json`, `metrics.json`).
2. **Serve** it with a **FastAPI** backend (`/options`, `/health`, `/predict`).
3. **Guide** a user with a small **HTML/CSS/JS** form that calls the API and shows the estimate.
4. **Deploy** the whole application and model on **Vercel**.

A user picks a car model, year, mileage and fuel, and gets an estimated price in PKR with a typical range and a warning when the estimate is less reliable.

## The model (from Lab 06)
- Data: `pakistan_used_cars_clean.csv`, 6 popular cars (Alto, City IVTEC, Civic, Corolla GLI, Cultus VXR, Mehran VXR), cash ads, 2005-2018, Petrol/CNG, 1-40 lakh, 1,000-300,000 km. 3,828 ads.
- Features: `Age` (= 2020 - Year), `KM_k` (km in thousands), `CNG` (1/0), one-hot `Model` (Alto is the reference).
- Algorithm: scikit-learn `LinearRegression` inside a `Pipeline`, 80/20 split, `random_state=42`.
- Test results: **MAE 1.24 lakh · RMSE 1.83 lakh · R² 0.897**.

Formula (price in lakh):
```
Price = 14.50 - 0.68*Age - 0.012*KM_k - 0.10*CNG + model_effect
model_effect: Alto 0 | Civic +8.93 | Corolla GLI +6.83 | City +5.21 | Cultus +0.26 | Mehran -2.98
```
Example: 2016 Civic, 60,000 km, Petrol -> about **20.01 lakh** (PKR 2,001,000).

## API
| Method | Route | Purpose |
|---|---|---|
| GET | `/options` | Car models, fuels and allowed year/km ranges for the form |
| GET | `/health` | Is the API running and the model loaded |
| POST | `/predict` | Send car details, get an estimate |
| GET | `/docs` | Auto-generated interactive API docs |

Request:
```json
{"model": "Civic", "year": 2016, "km": 60000, "fuel": "Petrol"}
```
Response:
```json
{"estimate_lakh": 20.01, "estimate_pkr": 2001000, "range_lakh": [18.77, 21.25],
 "currency": "PKR", "warning": "Only 318 Civic ads were used for training, so treat this as rougher."}
```
The API validates every request (unknown model, negative km, etc. return a clear 422 error), and it logs each prediction without storing personal data.

## Project structure
```
backend/        main.py (routes) · schemas.py (request checks) · service.py (loads model, estimates) · tests/
public/         index.html · styles.css · app.js   (the web form)
saved-model/    model.joblib · metadata.json · input_schema.json · metrics.json
scripts/        train_model.py (retrain from the CSV and save) · pipeline_def.py
index.py        Vercel entrypoint
vercel.json · requirements.txt · .python-version · Dockerfile · render.yaml
Lab06.ipynb     original Lab 06 notebook
```

## Run locally
```bash
pip install -r requirements.txt pytest httpx
python scripts/train_model.py pakistan_used_cars_clean.csv   # optional: re-train and re-save the model
python -m pytest backend/tests -q                            # 7 tests
uvicorn backend.main:app --reload                            # open http://localhost:8000
```

## Deploy on Vercel
1. Push this folder to a GitHub repository.
2. On vercel.com choose **Add New -> Project**, import the repository and click **Deploy**. Vercel detects FastAPI from `requirements.txt` and uses `index.py`; the `public/` folder is served from its CDN.
3. Open the `.vercel.app` URL and check `/health`.

## Limitations
- The estimate is a guide, not a valuation.
- Only 6 car models and cars from 2005-2018 are supported. The form warns outside those ranges.
- Civic (318 ads) and City (286 ads) have fewer examples, so their estimates are rougher.
- A straight-line model assumes every car loses the same amount per year, which is not true for all cars. It can predict very low prices for very cheap cars, so the app shows a 1 lakh minimum with a warning.
- The "typical range" is the estimate plus or minus the average test error (MAE), not a guarantee.
