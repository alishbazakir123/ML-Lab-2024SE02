from typing import List, Literal, Optional

from pydantic import BaseModel, Field

CarModel = Literal["Alto", "City IVTEC", "Civic", "Corolla GLI", "Cultus VXR", "Mehran VXR"]
Fuel = Literal["Petrol", "CNG"]


class PredictRequest(BaseModel):
    model: CarModel = Field(..., description="Car model")
    year: int = Field(..., ge=1990, le=2020, description="Manufacturing year")
    km: int = Field(..., ge=0, le=2_000_000, description="Distance driven in km")
    fuel: Fuel = "Petrol"

    model_config = {"protected_namespaces": ()}


class PredictResponse(BaseModel):
    estimate_lakh: float
    estimate_pkr: int
    range_lakh: List[float]
    currency: str = "PKR"
    warning: Optional[str] = None


class ModelOption(BaseModel):
    name: str
    ads: int
    few_examples: bool
