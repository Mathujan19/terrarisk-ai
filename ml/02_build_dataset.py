"""Day 2: collect landslide points and clean them into one CSV.

Sources: NASA COOLR (downloaded) plus any CSV you put in data/raw/landslides/
(for example NBRO points). Day 3 will extend this script into the training table.
Output: data/processed/landslides.csv  (lat, lon, date, accuracy, source)
"""
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
MANUAL = ROOT / "data" / "raw" / "landslides"
OUT = ROOT / "data" / "processed" / "landslides.csv"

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


if __name__ == "__main__":
    main()
