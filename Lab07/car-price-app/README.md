# Used Car Price Estimator (Lab 07)
Name: Alishba Zakir · Roll No: 2024-SE-02 · CS-3105 Machine Learning Lab

Serves the Lab 06 multiple linear regression model (6 popular cars, price in lakh PKR) with FastAPI and a small HTML/CSS/JS form.

**Live URL:** `<paste your deployed URL here>`

## Structure
```
api/            main.py (routes) · schemas.py (validation) · service.py (model + estimate) · tests/
ui/             index.html · styles.css · app.js
saved-model/    model.joblib · metadata.json · input_schema.json · metrics.json
scripts/        train_model.py (retrain from CSV, saves model) · pipeline_def.py
Lab06.ipynb     original Lab 6 notebook
Dockerfile · render.yaml · requirements.txt
```

## Routes
| Method | Path | Job |
|---|---|---|
| GET | `/options` | models, fuels, allowed year/km ranges for the form |
| GET | `/health` | is the API and model ready |
| POST | `/predict` | `{"model":"Civic","year":2016,"km":60000,"fuel":"Petrol"}` -> estimate, range, warning |
| GET | `/docs` | auto-generated API docs |

## Run locally
```
pip install -r requirements.txt pytest httpx
python scripts/train_model.py pakistan_used_cars_clean.csv   # optional: re-saves saved-model/
python -m pytest api/tests -q
uvicorn api.main:app --reload     # open http://localhost:8000
```

## Deploy (Render, free)
1. Push this folder to a GitHub repo.
2. render.com -> New -> Web Service -> pick the repo. It reads `render.yaml`/`Dockerfile` (runtime: Docker, free plan).
3. After the build finishes, open the `https://<name>.onrender.com` URL. Check `/health`.

(Free instances sleep when idle; the first request can take ~30-60 s.)

## Notes
- Age = 2020 - Year, exactly as in Lab 6, so the model's reference year is 2020.
- Test metrics (same split as Lab 6): MAE 1.24 lakh, RMSE 1.83 lakh, R2 0.897.
- The range shown is estimate +/- the test MAE, a rough guide, not a guarantee.
- The form warns for Civic/City (few ads), years/km outside the training range, and when the linear model goes below ~1 lakh.
