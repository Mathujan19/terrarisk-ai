"""Day 1: download elevation and land cover, then build aligned 30 m rasters.

Outputs (data/processed, all EPSG:32644, same grid):
  elevation.tif, slope.tif (degrees), aspect.tif (degrees from north, -1 = flat),
  landcover.tif (ESA WorldCover class codes)
"""
from pathlib import Path

import numpy as np
import rasterio
import requests
from pyproj import Transformer
from rasterio.merge import merge
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

BBOX = (80.1, 6.3, 81.3, 7.7)   # hill country: west, south, east, north
CRS = "EPSG:32644"              # UTM 44N, units in metres
RES = 30
NODATA = -9999.0

DEM_NAMES = [f"Copernicus_DSM_COG_10_N{lat:02d}_00_E{lon:03d}_00_DEM"
             for lat in (6, 7) for lon in (80, 81)]
DEM_URLS = [f"https://copernicus-dem-30m.s3.amazonaws.com/{n}/{n}.tif" for n in DEM_NAMES]
LC_URLS = [
    "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
    f"ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"
    for tile in ("N06E078", "N06E081")
]

PLACES = {"Ratnapura": (6.6828, 80.3992), "Kandy": (7.2906, 80.6337),
          "Badulla": (6.9934, 81.0550)}


def download(url):
    path = RAW / url.rsplit("/", 1)[1]
    if path.exists():
        print("have", path.name)
        return path
    print("downloading", path.name)
    part = path.with_suffix(".part")    # a broken download is never mistaken for a full file
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(part, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    part.rename(path)
    return path


def target_grid():
    left, bottom, right, top = transform_bounds("EPSG:4326", CRS, *BBOX)
    left, top = np.floor(left / RES) * RES, np.ceil(top / RES) * RES
    width = int(np.ceil((right - left) / RES))
    height = int(np.ceil((top - bottom) / RES))
    return from_origin(left, top, RES, RES), width, height


def warp_to_grid(paths, resampling, dtype, nodata, transform, width, height):
    w, s, e, n = BBOX
    pad = 0.05                          # margin so the edges are filled after reprojection
    sources = [rasterio.open(p) for p in paths]
    mosaic, src_transform = merge(sources, bounds=(w - pad, s - pad, e + pad, n + pad))
    src_crs, src_nodata = sources[0].crs, sources[0].nodata
    for src in sources:
        src.close()

    out = np.full((height, width), nodata, dtype=dtype)
    reproject(mosaic[0], out,
              src_transform=src_transform, src_crs=src_crs, src_nodata=src_nodata,
              dst_transform=transform, dst_crs=CRS, dst_nodata=nodata,
              resampling=resampling)
    return out


def slope_aspect(elevation):
    z = np.where(elevation == NODATA, np.nan, elevation)
    d_row, d_col = np.gradient(z, RES)
    d_east, d_north = d_col, -d_row     # row numbers increase southwards
    slope = np.degrees(np.arctan(np.hypot(d_east, d_north)))
    aspect = np.degrees(np.arctan2(-d_east, -d_north)) % 360   # downhill direction
    aspect[slope == 0] = -1
    missing = np.isnan(slope)
    slope[missing] = NODATA
    aspect[missing] = NODATA
    return slope.astype("float32"), aspect.astype("float32")


def save(name, array, transform, nodata):
    profile = dict(driver="GTiff", height=array.shape[0], width=array.shape[1], count=1,
                   dtype=array.dtype, crs=CRS, transform=transform, nodata=nodata,
                   compress="deflate", tiled=True)
    with rasterio.open(OUT / name, "w", **profile) as dst:
        dst.write(array, 1)
    print("saved", name)


def check_places():
    to_utm = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
    layers = ["elevation", "slope", "aspect", "landcover"]
    for place, (lat, lon) in PLACES.items():
        xy = to_utm.transform(lon, lat)
        values = []
        for layer in layers:
            with rasterio.open(OUT / f"{layer}.tif") as src:
                values.append(f"{layer}={next(src.sample([xy]))[0]:.0f}")
        print(f"{place:10s}", "  ".join(values))


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    dem_paths = [download(u) for u in DEM_URLS]
    lc_paths = [download(u) for u in LC_URLS]
    transform, width, height = target_grid()

    elevation = warp_to_grid(dem_paths, Resampling.bilinear, "float32", NODATA,
                             transform, width, height)
    save("elevation.tif", elevation, transform, NODATA)
    slope, aspect = slope_aspect(elevation)
    save("slope.tif", slope, transform, NODATA)
    save("aspect.tif", aspect, transform, NODATA)
    landcover = warp_to_grid(lc_paths, Resampling.mode, "uint8", 0,
                             transform, width, height)
    save("landcover.tif", landcover, transform, 0)
    check_places()


if __name__ == "__main__":
    main()
