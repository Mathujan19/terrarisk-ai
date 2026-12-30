from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)


class Terrain(BaseModel):
    elevation_m: float
    slope_deg: float


class Factor(BaseModel):
    feature: str
    effect: str          # "raises" or "lowers"
    strength: float      # 0-1, relative to the strongest factor


class PredictResponse(BaseModel):
    susceptibility: int | None      # 0-100 relative index; null on gentle slopes
    note: str | None = None
    rain_24h_mm: float | None
    rain_level: int | None
    terrain: Terrain
    factors: list[Factor]
