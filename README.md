# TerraRisk AI

Relative landslide risk for Sri Lanka's hill country. A portfolio prototype, not an official warning system.

## Setup (Windows)

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r ml/requirements.txt
```

## Pipeline

```bash
python ml/01_prepare_rasters.py   # elevation, slope, aspect, land cover
python ml/02_build_dataset.py     # clean landslide points
```

Extra landslide CSVs (with latitude and longitude columns) go in `data/raw/landslides/`.
The `data/` folder is not committed.
