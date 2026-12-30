import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.getenv("TERRARISK_DATA", ROOT / "data"))
PROCESSED = DATA / "processed"
ARTIFACTS = DATA / "artifacts"
BBOX = (80.1, 6.3, 81.3, 7.7)     # west, south, east, north
