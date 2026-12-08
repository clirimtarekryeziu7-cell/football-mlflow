"""Load the registered 'champion' model from the MLflow registry and score the most recent season."""
import argparse

import mlflow

from features import FEATURES, build_features, load_matches
from train import MODEL_NAME

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default="data")
ap.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
args = ap.parse_args()

mlflow.set_tracking_uri(args.tracking_uri)
model = mlflow.xgboost.load_model(f"models:/{MODEL_NAME}@champion")
m = build_features(load_matches(args.data_dir))
last = m[m.season == m.season.max()].copy()
last["p_over25"] = model.predict_proba(last[FEATURES])[:, 1]
print(last[["date", "league", "HomeTeam", "AwayTeam", "p_over25", "over25"]].tail(10).to_string(index=False))
