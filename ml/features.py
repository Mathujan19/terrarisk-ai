"""Terrain features shared by training and the API, so both compute them the same way."""
import numpy as np

LANDCOVER_CLASSES = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]   # ESA WorldCover codes
FEATURES = ["elevation", "slope", "aspect_sin", "aspect_cos"] + [
    f"landcover_{c}" for c in LANDCOVER_CLASSES]
MIN_SLOPE = 5.0     # the model is only trained and used on slopes above this
WATER = 80


def make_row(elevation, slope, aspect, landcover):
    """Feature values in FEATURES order. An aspect of -1 means flat ground."""
    flat = aspect < 0
    angle = np.radians(aspect)
    return [float(elevation), float(slope),
            0.0 if flat else float(np.sin(angle)),
            0.0 if flat else float(np.cos(angle))] + [
            float(landcover == c) for c in LANDCOVER_CLASSES]
