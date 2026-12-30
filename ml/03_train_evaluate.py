"""Train the susceptibility model and score it with spatial cross-validation."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from features import FEATURES

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "data" / "processed" / "training.csv"
ARTIFACTS = ROOT / "data" / "artifacts"

PARAMS = dict(n_estimators=200, max_depth=3, learning_rate=0.05,
              subsample=0.8, colsample_bytree=0.8, random_state=42)


def cross_validate(df):
    """Each sample is scored by a model that never saw its 10 km block."""
    folds = min(5, df.block.nunique())
    if folds < 2:
        raise SystemExit("Need landslides in at least two 10 km blocks")
    scores = np.zeros(len(df))
    for train, test in GroupKFold(n_splits=folds).split(df, df.label, df.block):
        model = xgb.XGBClassifier(**PARAMS)
        model.fit(df.iloc[train][FEATURES], df.label.iloc[train])
        scores[test] = model.predict_proba(df.iloc[test][FEATURES])[:, 1]
    return {"folds": folds,
            "roc_auc": round(float(roc_auc_score(df.label, scores)), 3),
            "pr_auc": round(float(average_precision_score(df.label, scores)), 3)}


def main():
    df = pd.read_csv(TABLE)
    positives = int(df.label.sum())
    if positives < 100:
        print(f"WARNING: only {positives} landslides. Do not trust or report these scores.")
    metrics = cross_validate(df)
    print("spatial cross-validation:", metrics)

    model = xgb.XGBClassifier(**PARAMS)
    model.fit(df[FEATURES], df.label)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    model.save_model(ARTIFACTS / "model.json")
    meta = {"features": FEATURES, "landslides": positives, "samples": len(df), **metrics}
    (ARTIFACTS / "feature_metadata.json").write_text(json.dumps(meta, indent=2))

    contribs = model.get_booster().predict(xgb.DMatrix(df[FEATURES]), pred_contribs=True)
    importance = pd.Series(np.abs(contribs[:, :-1]).mean(axis=0), index=FEATURES)
    print("mean |SHAP| (log-odds):")
    print(importance.sort_values(ascending=False).head(6).round(3).to_string())


if __name__ == "__main__":
    main()
