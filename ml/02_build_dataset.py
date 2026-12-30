"""Collect and clean landslide points, then build the training table.

Sources: NASA COOLR (downloaded) plus any CSV you put in data/raw/landslides/
(for example NBRO points). Run 01_prepare_rasters.py first.
Outputs in data/processed:
  landslides.csv  cleaned points (lat, lon, date, accuracy, source)
  training.csv    features, label (1 = landslide) and spatial block for each sample
"""
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import requests
from pyproj import Transformer

from features import FEATURES, MIN_SLOPE, WATER, make_row

ROOT = Path(__file__).resolve().parents[1]
MANUAL = ROOT / "data" / "raw" / "landslides"
PROCESSED = ROOT / "data" / "processed"
OUT = PROCESSED / "landslides.csv"
LAYERS = ["elevation", "slope", "aspect", "landcover"]
SAFE_PER_LANDSLIDE = 3
MIN_DISTANCE = 500      # metres between a safe sample and any known landslide
BLOCK = 10_000          # spatial cross-validation block size in metres

BBOX = (80.1, 6.3, 81.3, 7.7)          # same area as 01_prepare_rasters.py
GOOD_ACCURACY = {"exact", "1km"}       # NASA labels precise enough to keep
NASA_URL = ("https://gis.earthdata.nasa.gov/gis05/rest/services/Landslides/"
            "COOLR_Reports_Points/FeatureServer/0/query")
COLUMNS = ["lat", "lon", "date", "accuracy", "source"]
ALIASES = {"latitude": "lat", "longitude": "lon", "lng": "lon", "long": "lon",
           "event_date": "date", "location_accuracy": "accuracy"}


def fetch_nasa():
    params = {"where": "1=1", "geometry": ",".join(map(str, BBOX)),
              "geometryType": "esriGeometryEnvelope", "inSR": 4326, "outSR": 4326,
              "spatialRel": "esriSpatialRelIntersects", "outFields": "*", "f": "json"}
    r = requests.get(NASA_URL, params=params, timeout=60)
    r.raise_for_status()
    body = r.json()
    if "error" in body:
        raise RuntimeError(body["error"])
    rows = []
    for feature in body["features"]:
        a, g = feature["attributes"], feature["geometry"]
        date = a.get("event_date")     # milliseconds since 1970
        rows.append({"lat": g["y"], "lon": g["x"],
                     "date": None if date is None else pd.to_datetime(date, unit="ms"),
                     "accuracy": a.get("location_accuracy") or "unknown",
                     "source": "nasa"})
    return pd.DataFrame(rows, columns=COLUMNS)


def read_manual(path):
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.rename(columns=ALIASES)
    if not {"lat", "lon"} <= set(df.columns):
        raise ValueError(f"{path.name} needs latitude and longitude columns")
    df["source"] = path.stem
    return df.reindex(columns=COLUMNS)


def clean(df):
    df = df.copy()
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df = df.dropna(subset=["lat", "lon"])
    west, south, east, north = BBOX
    df = df[df.lon.between(west, east) & df.lat.between(south, north)]

    # NASA points must be precise; other files are trusted unless they say otherwise
    accuracy = df["accuracy"].astype("string").str.lower().str.replace(" ", "")
    df = df[(df.source != "nasa") | accuracy.isin(GOOD_ACCURACY).fillna(False)]

    # treat points within about 30 m (one pixel) as the same landslide
    cell = pd.DataFrame({"y": (df.lat / 0.0003).round(), "x": (df.lon / 0.0003).round()})
    df = df[~cell.duplicated()]
    df["date"] = pd.to_datetime(df["date"], errors="coerce", format="mixed").dt.date
    return df.reset_index(drop=True)


def read_layers():
    arrays, transform = {}, None
    for name in LAYERS:
        with rasterio.open(PROCESSED / f"{name}.tif") as src:
            arrays[name] = src.read(1)
            transform, crs = src.transform, src.crs
    return arrays, transform, crs


def build_training(points, seed=42):
    """One row per usable landslide, plus safe samples from sloping land away from them."""
    layers, transform, crs = read_layers()
    slope, landcover = layers["slope"], layers["landcover"]
    usable = ((slope > MIN_SLOPE) & (layers["elevation"] != -9999)
              & (landcover != 0) & (landcover != WATER))
    height, width = slope.shape

    to_grid = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    x, y = to_grid.transform(points.lon.to_numpy(), points.lat.to_numpy())
    cols, rows = ~transform * (np.asarray(x), np.asarray(y))
    rows, cols = np.floor(rows).astype(int), np.floor(cols).astype(int)
    inside = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    known = np.column_stack([x, y])[inside]
    positive = [(r, c) for r, c in zip(rows[inside], cols[inside]) if usable[r, c]]
    if not positive:
        raise SystemExit("No landslide point falls on usable sloping ground")

    rng = np.random.default_rng(seed)
    flat_index = np.flatnonzero(usable)
    wanted = SAFE_PER_LANDSLIDE * len(positive)
    safe, seen = [], set(positive)
    for index in rng.permutation(flat_index):
        r, c = divmod(int(index), width)
        px, py = transform * (c + 0.5, r + 0.5)
        if (r, c) in seen or np.hypot(known[:, 0] - px, known[:, 1] - py).min() < MIN_DISTANCE:
            continue
        safe.append((r, c))
        if len(safe) == wanted:
            break

    records = []
    for label, cells in ((1, positive), (0, safe)):
        for r, c in cells:
            px, py = transform * (c + 0.5, r + 0.5)
            row = make_row(*(layers[name][r, c] for name in LAYERS))
            records.append(row + [label, f"{int(px // BLOCK)}_{int(py // BLOCK)}"])
    print(f"training table: {len(positive)} landslides, {len(safe)} safe samples "
          f"({len(points) - len(positive)} points not on usable slopes)")
    return pd.DataFrame(records, columns=FEATURES + ["label", "block"])


def main():
    frames = []
    try:
        frames.append(fetch_nasa())
    except (requests.RequestException, RuntimeError, ValueError, KeyError) as e:
        print("NASA download failed:", e)
    frames += [read_manual(p) for p in sorted(MANUAL.glob("*.csv"))]
    frames = [f for f in frames if not f.empty]
    if not frames:
        raise SystemExit("No points found. Put a CSV in data/raw/landslides/")

    raw = pd.concat(frames, ignore_index=True)
    points = clean(raw)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    points.to_csv(OUT, index=False)
    print(f"read {len(raw)} points, kept {len(points)}")
    print(points.source.value_counts().to_string())
    build_training(points).to_csv(PROCESSED / "training.csv", index=False)


if __name__ == "__main__":
    main()
