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
python ml/02_build_dataset.py     # clean points, build training table
python ml/03_train_evaluate.py    # train and cross-validate the model
```

Extra landslide CSVs (with latitude and longitude columns) go in `data/raw/landslides/`.
The `data/` folder is not committed.

## API

```bash
uvicorn backend.app.main:app --reload
```

Open http://127.0.0.1:8000/docs to try `POST /api/v1/predict`:

```json
{ "lat": 6.9, "lon": 80.6 }
```

The score is a relative index, not a probability. Rain levels use 75, 100 and 150 mm in 24 hours,
from Open-Meteo estimates. Always follow official NBRO warnings.

## Tests

```bash
python -m pytest backend/tests
```
