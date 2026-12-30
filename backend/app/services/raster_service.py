import rasterio
from pyproj import Transformer

from backend.app import config

LAYERS = ["elevation", "slope", "aspect", "landcover"]


class OutsideArea(ValueError):
    pass


def sample(lat: float, lon: float) -> dict:
    """Terrain values at one point. The rasters are in UTM, so convert first."""
    west, south, east, north = config.BBOX
    if not (west <= lon <= east and south <= lat <= north):
        raise OutsideArea("Point is outside the supported hill-country area")

    values = {}
    for name in LAYERS:
        with rasterio.open(config.PROCESSED / f"{name}.tif") as src:
            to_grid = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
            value = next(src.sample([to_grid.transform(lon, lat)], masked=True))[0]
            if value is None or getattr(value, "mask", False):
                raise OutsideArea(f"No {name} data at this point")
            values[name] = float(value)
    return values
