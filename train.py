"""Train candidates, tune Random Forest, select on validation only, test once."""
import json, warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (f1_score, precision_score, recall_score, accuracy_score,
                             confusion_matrix, classification_report)
from sklearn.base import BaseEstimator, TransformerMixin
from src.config import RAW, PROCESSED, ARTIFACTS, INPUT_COLUMNS, TARGET, ID_COLUMN
from src.features import engineer_features, BASE, DERIVED, build_feature_store

class FeatureBuilder(BaseEstimator, TransformerMixin):
    def __init__(self, include_derived=True):
        self.include_derived = include_derived
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        return engineer_features(pd.DataFrame(X, columns=INPUT_COLUMNS),
                                 include_derived=self.include_derived)

def make_pipeline(model, include_derived=True):
    numeric = BASE + (DERIVED if include_derived else [])
    binary = ["redundancy_available", "exam_session"]
    numeric = [c for c in numeric if c not in binary]
    prep = ColumnTransformer([
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")),
                              ("scaler", StandardScaler())]), numeric),
        ("binary", SimpleImputer(strategy="most_frequent"), binary)
    ])
    return Pipeline([("features", FeatureBuilder(include_derived)),
                     ("preprocess", prep), ("model", model)])

def metrics(y, pred):
    return {
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "precision_macro": float(precision_score(y, pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y, pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "confusion_matrix": confusion_matrix(y, pred).tolist()
    }

def split_data(df):
    train, temp = train_test_split(df, test_size=0.40, random_state=21,
                                   stratify=df[TARGET])
    val, test = train_test_split(temp, test_size=0.50, random_state=21,
                                 stratify=temp[TARGET])
    return train, val, test

def main():
    warnings.filterwarnings("ignore")
    ARTIFACTS.mkdir(exist_ok=True, parents=True)
    PROCESSED.mkdir(exist_ok=True, parents=True)
    v1 = pd.read_csv(RAW / "network_latency_v1.csv")
    v2 = pd.read_csv(RAW / "network_latency_v2.csv")
    feature_store = build_feature_store(v1, v2, PROCESSED / "network_latency_feature_store.csv")

    splits = {}
    for name, df in [("V1", v1), ("V2", v2)]:
        tr, va, te = split_data(df)
        splits[name] = (tr, va, te)
        for label, part in zip(["train", "validation", "test"], [tr, va, te]):
            part.to_csv(PROCESSED / f"{name.lower()}_{label}.csv", index=False)

    # Pooled splits preserve each version's split membership (no re-splitting).
    train = pd.concat([splits["V1"][0], splits["V2"][0]], ignore_index=True)
    val = pd.concat([splits["V1"][1], splits["V2"][1]], ignore_index=True)
    test = pd.concat([splits["V1"][2], splits["V2"][2]], ignore_index=True)

    Xtr, ytr = train[INPUT_COLUMNS], train[TARGET]
    Xv, yv = val[INPUT_COLUMNS], val[TARGET]

    candidates = []
    # Feature combination comparison: base-only vs base + two engineered features.
    for engineered in [False, True]:
        lr = make_pipeline(LogisticRegression(max_iter=1500, class_weight="balanced"),
                           engineered)
        lr.fit(Xtr, ytr)
        candidates.append((f"LogisticRegression_{'engineered' if engineered else 'base'}",
                          lr, metrics(yv, lr.predict(Xv)), engineered))

    # Random Forest tuning is performed only on training data.
    rf_base = make_pipeline(RandomForestClassifier(random_state=21, class_weight="balanced"),
                            True)
    search = GridSearchCV(
        rf_base,
        {"model__n_estimators": [150, 250],
         "model__max_depth": [None, 8, 14],
         "model__min_samples_leaf": [1, 3]},
        scoring="f1_macro",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=21),
        n_jobs=-1
    )
    search.fit(Xtr, ytr)
    rf = search.best_estimator_
    candidates.append(("TunedRandomForest", rf, metrics(yv, rf.predict(Xv)), True))

    gb = make_pipeline(HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.08, max_leaf_nodes=15, random_state=21), True)
    gb.fit(Xtr, ytr)
    candidates.append(("HistGradientBoosting", gb, metrics(yv, gb.predict(Xv)), True))

    comparison = []
    for name, model, m, eng in candidates:
        comparison.append({"model": name, "features": "base+derived" if eng else "base",
                           **{k:v for k,v in m.items() if k != "confusion_matrix"},
                           "confusion_matrix": m["confusion_matrix"]})
    pd.DataFrame(comparison).to_csv(ARTIFACTS / "validation_model_comparison.csv", index=False)
    best_name, best_model, best_val, _ = max(candidates, key=lambda item: item[2]["macro_f1"])

    # Refit selected configuration on train + validation only, then evaluate locked test once.
    final_model = best_model
    final_model.fit(pd.concat([Xtr, Xv]), pd.concat([ytr, yv]))
    joblib.dump(final_model, ARTIFACTS / "network_latency_pipeline.joblib")

    test_sets = {
        "V1": splits["V1"][2],
        "V2": splits["V2"][2],
        "Pooled": test
    }
    report = {"selected_model": best_name, "validation_metrics": best_val,
              "random_forest_best_params": search.best_params_, "test_results": {}}
    for name, part in test_sets.items():
        pred = final_model.predict(part[INPUT_COLUMNS])
        report["test_results"][name] = metrics(part[TARGET], pred)
        report["test_results"][name]["records"] = int(len(part))

    # Logistic Regression baseline on pooled train+validation.
    baseline = make_pipeline(LogisticRegression(max_iter=1500), False)
    baseline.fit(pd.concat([Xtr, Xv]), pd.concat([ytr, yv]))
    joblib.dump(baseline, ARTIFACTS / "baseline_pipeline.joblib")
    report["baseline_test_results"] = {}
    for name, part in test_sets.items():
        report["baseline_test_results"][name] = metrics(
            part[TARGET], baseline.predict(part[INPUT_COLUMNS]))

    with open(ARTIFACTS / "evaluation_report.json", "w") as f:
        json.dump(report, f, indent=2)
    with open(ARTIFACTS / "model_metadata.json", "w") as f:
        json.dump({"model_name": best_name, "input_columns": INPUT_COLUMNS,
                   "target": TARGET, "feature_store": "data/processed/network_latency_feature_store.csv"}, f, indent=2)

    # MLflow is optional at import time but enabled when installed.
    try:
        import mlflow
        mlflow.set_tracking_uri("file:./mlruns")
        mlflow.set_experiment("SET07_Network_Latency_Breach")
        for name, model, m, eng in candidates:
            with mlflow.start_run(run_name=name):
                mlflow.log_param("data_versions", "V1+V2")
                mlflow.log_param("feature_set", "base+derived" if eng else "base")
                mlflow.log_param("random_state", 21)
                mlflow.log_metric("validation_macro_f1", m["macro_f1"])
                mlflow.log_metric("validation_precision_macro", m["precision_macro"])
                mlflow.log_metric("validation_recall_macro", m["recall_macro"])
                mlflow.log_metric("validation_accuracy", m["accuracy"])
                if name == "TunedRandomForest":
                    for k, v in search.best_params_.items():
                        mlflow.log_param(k, v)
        with mlflow.start_run(run_name="FINAL_REGISTERED_MODEL"):
            mlflow.log_param("selected_model", best_name)
            mlflow.log_metric("validation_macro_f1", best_val["macro_f1"])
            mlflow.sklearn.log_model(final_model, "model",
                registered_model_name="SET07_NetworkLatencyBreach")
    except Exception as exc:
        print("MLflow tracking skipped:", exc)

    print(json.dumps(report, indent=2))
    print("Selected model:", best_name)

if __name__ == "__main__":
    main()
