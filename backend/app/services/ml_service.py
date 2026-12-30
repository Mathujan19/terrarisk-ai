import json

import numpy as np
import xgboost as xgb

from backend.app import config
from ml.features import FEATURES, MIN_SLOPE, WATER, make_row


class Model:
    def __init__(self):
        meta = json.loads((config.ARTIFACTS / "feature_metadata.json").read_text())
        if meta["features"] != FEATURES:
            raise RuntimeError("Model was trained with different features. Train it again.")
        self.booster = xgb.Booster()
        self.booster.load_model(config.ARTIFACTS / "model.json")

    def predict(self, terrain: dict):
        """Returns (score, note, factors)."""
        if terrain["landcover"] == WATER:
            return None, "Water: the model is not used", []
        if terrain["slope"] <= MIN_SLOPE:
            return None, "Gentle slope: low susceptibility, the model is not used", []

        row = make_row(terrain["elevation"], terrain["slope"],
                       terrain["aspect"], terrain["landcover"])
        data = xgb.DMatrix(np.array([row]), feature_names=FEATURES)
        score = int(round(float(self.booster.predict(data)[0]) * 100))
        contribs = self.booster.predict(data, pred_contribs=True)[0][:-1]   # drop the bias

        groups: dict[str, float] = {}
        for name, value in zip(FEATURES, contribs):
            group = name.split("_")[0]          # aspect_sin -> aspect
            group = "land_cover" if group == "landcover" else group
            groups[group] = groups.get(group, 0.0) + float(value)
        largest = max(abs(v) for v in groups.values()) or 1.0
        factors = [{"feature": g, "effect": "raises" if v > 0 else "lowers",
                    "strength": round(abs(v) / largest, 2)}
                   for g, v in sorted(groups.items(), key=lambda kv: -abs(kv[1])) if v != 0]
        return score, None, factors
