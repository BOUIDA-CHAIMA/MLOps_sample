"""TP1 : entraîner, évaluer et sauvegarder un modèle simple (Iris)."""
import json
from pathlib import Path

import joblib
import yaml
from sklearn.datasets import load_iris
from sklearn.linear_model import (LogisticRegression)
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "model.joblib"
METRICS_PATH = ROOT / "metrics.json"


def load_params() -> dict:
    with open(ROOT / "params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    params = load_params()

    # 1. Données
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data,
        iris.target,
        test_size=params["data"]["test_size"],
        random_state=params["data"]["random_state"],
        stratify=iris.target,
    )

    # 2. Modèle : un Pipeline garde le prétraitement ET le modèle ensemble,
    #    ainsi la mise en production applique exactement les mêmes étapes.
    model = Pipeline([
        ("clf", LogisticRegression(
            C=params["model"]["C"],
            max_iter=params["model"]["max_iter"],
        )),
    ])
    model.fit(X_train, y_train)

    # 3. Évaluation sur des données jamais vues
    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "f1_macro": round(float(f1_score(y_test, y_pred, average="macro")), 4),
    }

    # 4. Sauvegarde du modèle (artefact) et des métriques
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(
        {"model": model, "target_names": list(iris.target_names)},
        MODEL_PATH,
    )
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    size_kb = MODEL_PATH.stat().st_size / 1024
    print(f"Métriques : {metrics}")
    print(f"Modèle sauvegardé : {MODEL_PATH} ({size_kb:.1f} Ko)")


if __name__ == "__main__":
    main()