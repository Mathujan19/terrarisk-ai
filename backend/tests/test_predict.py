"""Uses small made-up rasters and a tiny model, so no downloads are needed."""
import json

import numpy as np
import pytest
import rasterio
import xgboost as xgb
from fastapi.testclient import TestClient
from pyproj import Transformer
from rasterio.transform import from_origin

from backend.app import config, main
from backend.app.services import weather_service
from ml.features import FEATURES, make_row

LAT, LON = 6.9, 80.6


@pytest.fixture
def client(tmp_path, monkeypatch):
    processed, artifacts = tmp_path / "processed", tmp_path / "artifacts"
    processed.mkdir()
    artifacts.mkdir()
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:32644", always_xy=True).transform(LON, LAT)
    for name, value in {"elevation": 800, "slope": 30, "aspect": 90, "landcover": 10}.items():
        with rasterio.open(processed / f"{name}.tif", "w", driver="GTiff", width=100,
                           height=100, count=1, dtype="float32", crs="EPSG:32644",
                           transform=from_origin(x - 1500, y + 1500, 30, 30),
                           nodata=-9999) as dst:
            dst.write(np.full((100, 100), value, "float32"), 1)

    rows = np.array([make_row(800, s, 90, 10) for s in range(6, 46)] * 3)
    labels = (rows[:, 1] > 25).astype(int)
    model = xgb.XGBClassifier(n_estimators=20, max_depth=2)
    model.fit(rows, labels)
    model.get_booster().feature_names = FEATURES
    model.save_model(artifacts / "model.json")
    (artifacts / "feature_metadata.json").write_text(json.dumps({"features": FEATURES}))

    async def fake_rain(lat, lon):
        return 120.0

    monkeypatch.setattr(config, "PROCESSED", processed)
    monkeypatch.setattr(config, "ARTIFACTS", artifacts)
    monkeypatch.setattr(weather_service, "rain_24h", fake_rain)
    with TestClient(main.app) as test_client:
        yield test_client


@pytest.mark.parametrize("mm, level", [(0, 0), (75, 0), (76, 1), (101, 2), (151, 3)])
def test_rain_levels(mm, level):
    assert weather_service.rain_level(mm) == level


def test_total_ignores_future_and_old_hours():
    now = 1_000_000
    times = [now - 3600 * h for h in range(30, -5, -1)]
    assert weather_service.total_last_24h(
        {"time": times, "precipitation": [1.0] * len(times)}, now) == 24.0


def test_health(client):
    assert client.get("/api/v1/health").json() == {"model_loaded": True, "rasters_found": True}


def test_predict_steep_slope(client):
    body = client.post("/api/v1/predict", json={"lat": LAT, "lon": LON}).json()
    assert body["susceptibility"] > 50
    assert body["rain_level"] == 2
    assert body["factors"][0]["feature"] == "slope"
    assert body["factors"][0]["effect"] == "raises"


def test_outside_area(client):
    assert client.post("/api/v1/predict", json={"lat": 9.6, "lon": 80.0}).status_code == 422


def test_inside_box_but_no_data(client):
    assert client.post("/api/v1/predict", json={"lat": 7.5, "lon": 81.2}).status_code == 422
