"""TP5 : calculer la "référence" pour détecter la dérive des données.

On lit data/train.csv (les fleurs vues pendant l'entraînement) et on écrit,
pour chaque mesure, sa moyenne et son écart-type dans serving/reference_stats.json.
L'API compare ensuite les fleurs qu'elle reçoit à ces valeurs.

À relancer après chaque nouvel entraînement sur de nouvelles données :
    python src/make_reference_stats.py
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "serving" / "reference_stats.json"

# Les colonnes du CSV ont des noms longs ("sepal length (cm)") :
# on les renomme comme les champs de l'API.
COLUMNS = {
    "sepal length (cm)": "sepal_length",
    "sepal width (cm)": "sepal_width",
    "petal length (cm)": "petal_length",
    "petal width (cm)": "petal_width",
}


def main() -> None:
    train = pd.read_csv(ROOT / "data" / "train.csv").rename(columns=COLUMNS)
    stats = {
        name: {
            "mean": round(float(train[name].mean()), 4),
            "std": round(float(train[name].std()), 4),
        }
        for name in COLUMNS.values()
    }
    OUT_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Référence écrite dans {OUT_PATH} :")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
