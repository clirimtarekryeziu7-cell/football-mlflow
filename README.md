# Football over/under 2.5 goals: experiment tracking with MLflow

A small MLOps project built on top of my Machine Learning 2 semester project at Prague University of Economics and
Business. It predicts whether a football match ends with 3 or more goals, and shows how the model is tracked,
versioned and served with MLflow.

## What it shows

| MLOps step | How it is done here |
|---|---|
| Leakage-safe features | Every feature (Elo rating, last-5-match form) uses only matches played **before** kick-off (`shift(1)`) |
| Time-based split | Train on the oldest seasons, choose settings on the next season, test once on the latest season |
| Experiment tracking | Each XGBoost configuration is one MLflow run, with its parameters, validation metrics and model |
| Model versioning | The best run (lowest validation log loss) is registered in the MLflow Model Registry with the alias `champion` |
| Reproducibility | Fixed seed, a data-version tag on every run, pinned requirements |
| Serving | `predict.py` loads `models:/over-under-xgboost@champion` from the registry, not from a file path |

## Run it

```bash
pip install -r requirements.txt

# real data: data/<country>/<league>/<season>.csv  (football-data.co.uk format, season files named 1920.csv, 2021.csv ...)
# or try it on synthetic data first:
python make_sample_data.py

python train.py --data-dir data
python predict.py --data-dir data
mlflow ui --backend-store-uri sqlite:///mlflow.db     # open http://127.0.0.1:5000
```

## Files

| file | purpose |
|---|---|
| `features.py` | loading the match files, Elo ratings and rolling form features |
| `train.py` | time split, one MLflow run per configuration, test of the best model, registration |
| `predict.py` | scores the latest season with the registered `champion` model |
| `make_sample_data.py` | synthetic data in the same layout, for a quick test |

## Results

Trained on 2019/20–2022/23, validated on 2023/24, tested once on 2024/25 (11 markets, 21 leagues).
The best run (max_depth 2, learning_rate 0.05, chosen by validation log loss) reached **54.1% test accuracy**
(log loss 0.688). Deep, weakly regularised trees did worst, a sign of overfitting on noisy match data.
![MLflow runs](docs/mlflow_runs.png)

## Context

The full semester project compared five model classes, ran leakage tests and priced the value of extra match data for
a bookmaker. Over/under 2.5 is hard to predict: even the bookmakers' own odds are right about 57% of the time, so
accuracies in the mid-50s are expected for honest pre-match models.
