"""Training and inference for flight price estimation."""
import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL = ["from", "to", "flightType", "agency"]
NUMERIC = ["time", "distance"]
FEATURES = CATEGORICAL + NUMERIC


def split_groups(df):
    """Keep both trips and identical feature combinations within one split."""
    trips, trip_values = pd.factorize(df["travelCode"])
    features, _ = pd.factorize(pd.MultiIndex.from_frame(df[FEATURES]))
    parent = list(range(len(trip_values) + int(features.max()) + 1))

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for trip, feature in zip(trips, features):
        a, b = find(int(trip)), find(len(trip_values) + int(feature))
        if a != b:
            parent[a] = b
    return np.array([find(int(trip)) for trip in trips])


def load_flights(path):
    """Read the original dataset and reject unusable training records."""
    df = pd.read_csv(path)
    required = set(FEATURES + ["price", "travelCode"])
    if missing := required.difference(df.columns):
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df = df.drop_duplicates().copy()
    for col in NUMERIC + ["price"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["price", "travelCode"])
    if len(df) < 20 or df["travelCode"].nunique() < 5:
        raise ValueError("At least 20 rows and five distinct trips are required")
    return df


def pipeline(estimator):
    """Fit all preprocessing inside the pipeline to avoid split leakage."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("encode", OneHotEncoder(handle_unknown="ignore"))])
    prep = ColumnTransformer([("numeric", numeric, NUMERIC),
                              ("categorical", categorical, CATEGORICAL)])
    return Pipeline([("preprocess", prep), ("regressor", estimator)])


def metrics(y, predicted):
    return {"mae": float(mean_absolute_error(y, predicted)),
            "rmse": float(np.sqrt(mean_squared_error(y, predicted))),
            "r2": float(r2_score(y, predicted))}


def train(data, output):
    """Select on validation trips and evaluate once on held-out trips."""
    import mlflow
    import mlflow.sklearn

    df = load_flights(data)
    x, y, groups = df[FEATURES], df["price"], split_groups(df)
    outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    dev, test = next(outer.split(x, y, groups))
    inner = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    a, b = next(inner.split(x.iloc[dev], y.iloc[dev], groups[dev]))
    training, validation = dev[a], dev[b]
    candidates = {"ridge": Ridge(alpha=10, solver="lsqr"),
                  "forest": RandomForestRegressor(n_estimators=80, min_samples_leaf=2,
                                                   random_state=42, n_jobs=2)}
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", Path("mlruns").resolve().as_uri()))
    mlflow.set_experiment("voyage-flight-price")
    with mlflow.start_run() as run:
        mlflow.log_params({"seed": 42, "split": "grouped_by_trip_and_features",
                           "rows": len(df), "train_rows": len(training),
                           "validation_rows": len(validation), "test_rows": len(test)})
        scores = {}
        for name, estimator in candidates.items():
            candidate = pipeline(estimator)
            candidate.fit(x.iloc[training], y.iloc[training])
            scores[name] = metrics(y.iloc[validation], candidate.predict(x.iloc[validation]))
            mlflow.log_metrics({f"validation_{name}_{k}": v for k, v in scores[name].items()})
        winner = min(scores, key=lambda name: scores[name]["rmse"])
        final = pipeline(candidates[winner])
        final.fit(x.iloc[dev], y.iloc[dev])
        test_scores = metrics(y.iloc[test], final.predict(x.iloc[test]))
        mlflow.log_param("selected_model", winner)
        mlflow.log_metrics({f"test_{k}": v for k, v in test_scores.items()})
        joblib.dump(final, out / "model.joblib")
        summary = {"run_id": run.info.run_id, "selected_model": winner,
                   "validation": scores, "test": test_scores}
        (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(out / "metrics.json"))
        mlflow.sklearn.log_model(final, artifact_path="model")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["validate", "train", "verify"])
    parser.add_argument("--data", default="dataset/flights.csv")
    parser.add_argument("--output", default="artifacts")
    args = parser.parse_args()
    if args.stage == "validate":
        print(f"Validated {len(load_flights(args.data))} flight rows")
    elif args.stage == "train":
        train(args.data, args.output)
    else:
        out = Path(args.output)
        model = joblib.load(out / "model.joblib")
        sample = pd.DataFrame([{"from": "Recife (PE)", "to": "Florianopolis (SC)",
                                "flightType": "economic", "agency": "CloudFy",
                                "time": 2.0, "distance": 700.0}])
        prediction = float(model.predict(sample)[0])
        if not np.isfinite(prediction):
            raise ValueError("Prediction is not finite")
        print(f"Verified model prediction: {prediction:.2f}")


if __name__ == "__main__":
    main()

