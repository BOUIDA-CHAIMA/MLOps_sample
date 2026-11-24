"""TP2 - étape 2 du pipeline : entraîner, évaluer, sauvegarder ET tracer dans MLflow."""
import json
from pathlib import Path

import joblib
import mlflow
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_PATH = ROOT / "models" / "model.joblib"
METRICS_PATH = ROOT / "metrics.json"
TARGET_NAMES = ["setosa", "versicolor", "virginica"]

# Base MLflow locale (un simple fichier). `mlflow ui` lit ce même fichier.
mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
mlflow.set_experiment("iris-classifier")


def build_model(model_params: dict) -> Pipeline:
    """Le type de modèle est un paramètre : on compare sans toucher au code."""
    model_type = model_params["type"]
    hp = model_params[model_type]
    if model_type == "logistic_regression":
        clf = LogisticRegression(**hp)
    elif model_type == "random_forest":
        clf = RandomForestClassifier(**hp)
    else:
        raise ValueError(f"Type de modèle inconnu : {model_type}")
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


def main() -> None:
    with open(ROOT / "params.yaml", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    X_train, y_train = train.drop(columns="target").values, train["target"]
    X_test, y_test = test.drop(columns="target").values, test["target"]

    model_type = params["model"]["type"]
    with mlflow.start_run(run_name=model_type):
        # 1. Paramètres : ce qu'on a essayé
        mlflow.log_param("model_type", model_type)
        mlflow.log_params(params["model"][model_type])
        mlflow.log_params({f"data_{k}": v for k, v in params["data"].items()})

        model = build_model(params["model"])
        model.fit(X_train, y_train)

        # 2. Métriques : ce que ça a donné
        y_pred = model.predict(X_test)
        metrics = {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "f1_macro": round(float(f1_score(y_test, y_pred, average="macro")), 4),
        }
        mlflow.log_metrics(metrics)

        # 3. Artefacts : le modèle lui-même
        MODEL_PATH.parent.mkdir(exist_ok=True)
        joblib.dump({"model": model, "target_names": TARGET_NAMES}, MODEL_PATH)
        METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        size_kb = MODEL_PATH.stat().st_size / 1024
        mlflow.log_metric("model_size_kb", round(size_kb, 1))
        mlflow.log_artifact(str(MODEL_PATH))  # le fichier exact qui partira sur le Hub

    print(f"[{model_type}] Métriques : {metrics}")
    print(f"Modèle sauvegardé : {MODEL_PATH} ({size_kb:.1f} Ko)")


if __name__ == "__main__":
    main()
