"""TP1 : recharger le modèle sauvegardé et prédire sur une nouvelle fleur.

Exemple :
    python src/predict.py 5.1 3.5 1.4 0.2
"""
import sys
from pathlib import Path

import joblib

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "model.joblib"


def predict(features: list[float]) -> str:
    bundle = joblib.load(MODEL_PATH)
    idx = bundle["model"].predict([features])[0]
    return bundle["target_names"][idx]


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit("Usage : python src/predict.py sepal_length sepal_width petal_length petal_width")
    print(predict([float(x) for x in sys.argv[1:]]))
