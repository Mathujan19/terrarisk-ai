from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.app import config
from backend.app.schemas import PredictRequest, PredictResponse
from backend.app.services import ml_service, raster_service, weather_service

state = {"model": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        state["model"] = ml_service.Model()
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        state["model"] = None
        print("Model not loaded:", error)
    yield


app = FastAPI(title="TerraRisk AI", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"],
                   allow_methods=["*"], allow_headers=["*"])


@app.get("/api/v1/health")
def health():
    rasters = all((config.PROCESSED / f"{n}.tif").exists() for n in raster_service.LAYERS)
    return {"model_loaded": state["model"] is not None, "rasters_found": rasters}


@app.post("/api/v1/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    if state["model"] is None:
        raise HTTPException(503, "Model is not trained yet")
    try:
        terrain = raster_service.sample(request.lat, request.lon)
    except raster_service.OutsideArea as error:
        raise HTTPException(422, str(error))

    score, note, factors = state["model"].predict(terrain)
    rain = await weather_service.rain_24h(request.lat, request.lon)
    return {"susceptibility": score, "note": note, "factors": factors,
            "rain_24h_mm": rain,
            "rain_level": None if rain is None else weather_service.rain_level(rain),
            "terrain": {"elevation_m": round(terrain["elevation"], 1),
                        "slope_deg": round(terrain["slope"], 1)}}
