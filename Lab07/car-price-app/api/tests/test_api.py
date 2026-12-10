from fastapi.testclient import TestClient

from api.main import app

GOOD = {"model": "Civic", "year": 2016, "km": 60000, "fuel": "Petrol"}


def client():
    return TestClient(app)


def test_health():
    with client() as c:
        r = c.get("/health")
        assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_options():
    with client() as c:
        j = c.get("/options").json()
        assert {m["name"] for m in j["models"]} == {"Alto", "City IVTEC", "Civic", "Corolla GLI", "Cultus VXR", "Mehran VXR"}


def test_predict_matches_lab6_notebook():
    # Lab 6 T7c: Civic 2016 60k petrol -> 20.01, Mehran 2012 90k CNG -> 4.93, Cultus 2017 30k petrol -> 12.37
    cases = [(GOOD, 20.01),
             ({"model": "Mehran VXR", "year": 2012, "km": 90000, "fuel": "CNG"}, 4.93),
             ({"model": "Cultus VXR", "year": 2017, "km": 30000, "fuel": "Petrol"}, 12.37)]
    with client() as c:
        for body, expected in cases:
            r = c.post("/predict", json=body)
            assert r.status_code == 200
            assert abs(r.json()["estimate_lakh"] - expected) < 0.05


def test_bad_model_rejected():
    with client() as c:
        assert c.post("/predict", json={**GOOD, "model": "Ferrari"}).status_code == 422


def test_negative_km_rejected():
    with client() as c:
        assert c.post("/predict", json={**GOOD, "km": -5}).status_code == 422


def test_out_of_range_gives_warning():
    with client() as c:
        r = c.post("/predict", json={**GOOD, "year": 1995})
        assert r.status_code == 200 and "outside" in r.json()["warning"]


def test_ui_served():
    with client() as c:
        assert c.get("/").status_code == 200
