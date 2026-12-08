"""Train XGBoost over/under 2.5 models, track every run with MLflow, and register the best one.

Usage:
    python train.py --data-dir data
    mlflow ui --backend-store-uri sqlite:///mlflow.db     # then open http://127.0.0.1:5000
"""
import argparse

import mlflow
import mlflow.xgboost
import pandas as pd
import xgboost as xgb
from mlflow.models import infer_signature
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

from features import FEATURES, build_features, load_matches

EXPERIMENT = "football-over-under-2.5"
MODEL_NAME = "over-under-xgboost"
SEED = 500

# A small, readable grid: each run is one configuration, so the MLflow UI compares them side by side.
CONFIGS = [
    {"max_depth": 2, "learning_rate": 0.05, "n_estimators": 300, "min_child_weight": 10},
    {"max_depth": 3, "learning_rate": 0.05, "n_estimators": 300, "min_child_weight": 10},
    {"max_depth": 4, "learning_rate": 0.03, "n_estimators": 400, "min_child_weight": 20},
    {"max_depth": 6, "learning_rate": 0.1, "n_estimators": 200, "min_child_weight": 1},
]


def time_split(m: pd.DataFrame):
    """Split by season, never at random: train on the oldest seasons, validate on the next, test on the last."""
    seasons = sorted(m.season.unique())
    if len(seasons) < 3:
        raise ValueError("need at least 3 seasons for a train / validation / test split")
    train = m[m.season.isin(seasons[:-2])]
    valid = m[m.season == seasons[-2]]
    test = m[m.season == seasons[-1]]
    return train, valid, test, seasons


def evaluate(model, df):
    p = model.predict_proba(df[FEATURES])[:, 1]
    y = df.over25
    return {"accuracy": accuracy_score(y, p > 0.5), "log_loss": log_loss(y, p), "roc_auc": roc_auc_score(y, p)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    args = ap.parse_args()

    mlflow.set_tracking_uri(args.tracking_uri)        # SQLite backend: needed for the model registry
    mlflow.set_experiment(EXPERIMENT)

    m = build_features(load_matches(args.data_dir))
    train, valid, test, seasons = time_split(m)
    print(f"train {seasons[:-2]} ({len(train):,}) | validation {seasons[-2]} ({len(valid):,}) | test {seasons[-1]} ({len(test):,})")

    best = None
    for i, cfg in enumerate(CONFIGS, 1):
        with mlflow.start_run(run_name=f"xgb-depth{cfg['max_depth']}-lr{cfg['learning_rate']}") as run:
            model = xgb.XGBClassifier(objective="binary:logistic", tree_method="hist", enable_categorical=True,
                                      random_state=SEED, n_jobs=2, **cfg)
            model.fit(train[FEATURES], train.over25)

            val = evaluate(model, valid)
            mlflow.log_params({**cfg, "seed": SEED, "features": len(FEATURES),
                               "train_seasons": ",".join(seasons[:-2]), "valid_season": seasons[-2]})
            mlflow.log_metrics({f"val_{k}": v for k, v in val.items()})
            mlflow.set_tag("data_version", f"{len(m)}_matches_{seasons[0]}-{seasons[-1]}")
            mlflow.xgboost.log_model(model, name="model",
                                     signature=infer_signature(valid[FEATURES], model.predict_proba(valid[FEATURES])[:, 1]))
            print(f"run {i}: {cfg} -> validation log loss {val['log_loss']:.4f}, accuracy {val['accuracy']:.4f}")
            if best is None or val["log_loss"] < best[1]:
                best = (run.info.run_id, val["log_loss"], cfg)

    # The best configuration is chosen on validation only; the test season is scored once, at the end.
    run_id, _, cfg = best
    best_model = mlflow.xgboost.load_model(f"runs:/{run_id}/model")
    test_scores = evaluate(best_model, test)
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics({f"test_{k}": v for k, v in test_scores.items()})
        mlflow.set_tag("selected", "best_validation_log_loss")

    version = mlflow.register_model(f"runs:/{run_id}/model", MODEL_NAME)
    mlflow.MlflowClient().set_registered_model_alias(MODEL_NAME, "champion", version.version)
    print(f"\nbest: {cfg}  |  test accuracy {test_scores['accuracy']:.4f}, log loss {test_scores['log_loss']:.4f}")
    print(f"registered as {MODEL_NAME} version {version.version} (alias 'champion')")


if __name__ == "__main__":
    main()
