"""Shared definition of the Lab 6 model as a scikit-learn Pipeline.

Column order matches Lab 6 Task 5: Age, KM_k, CNG, then the one-hot Model_ columns.
Alto is the reference category (dropped), exactly like get_dummies(drop_first=True).
"""
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

MODELS = ["Alto", "City IVTEC", "Civic", "Corolla GLI", "Cultus VXR", "Mehran VXR"]
FEATURES = ["Age", "KM_k", "CNG", "Model"]
REFERENCE_YEAR = 2020  # Lab 6 used Age = 2020 - Year


def build_pipeline() -> Pipeline:
    prep = ColumnTransformer(
        [
            ("num", "passthrough", ["Age", "KM_k", "CNG"]),
            ("cat", OneHotEncoder(categories=[MODELS], drop="first", sparse_output=False), ["Model"]),
        ]
    )
    return Pipeline([("prep", prep), ("reg", LinearRegression())])
