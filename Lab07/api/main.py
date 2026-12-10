import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .schemas import PredictRequest, PredictResponse
from .service import ModelService

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("car-api")
UI_DIR = Path(__file__).resolve().parent.parent / "ui"
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["service"] = ModelService()  # load the saved model once, at startup
    log.info("model loaded")
    yield


app = FastAPI(title="Used Car Price Estimator", version="1.0", lifespan=lifespan,
              description="Lab 07: Lab 06 multiple linear regression served with FastAPI.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/health")
def health():
    ok = "service" in state
    return {"status": "ok" if ok else "not ready", "model_loaded": ok}


@app.get("/options")
def options():
    return state["service"].options()


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    try:
        return state["service"].predict(req.model, req.year, req.km, req.fuel)
    except Exception:
        log.exception("prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed. Please try again later.")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(UI_DIR / "index.html")


app.mount("/", StaticFiles(directory=UI_DIR), name="ui")
