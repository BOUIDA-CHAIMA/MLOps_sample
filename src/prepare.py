"""TP2 - étape 1 du pipeline : préparer les données.

Écrit data/train.csv et data/test.csv. Ces fichiers sont versionnés par DVC,
pas par Git : Git ne garde que leur empreinte (dans dvc.lock).
"""
from pathlib import Path

import yaml
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def main() -> None:
    with open(ROOT / "params.yaml", encoding="utf-8") as f:
        params = yaml.safe_load(f)["data"]

    df = load_iris(as_frame=True).frame  # 4 mesures + colonne "target"
    train, test = train_test_split(
        df,
        test_size=params["test_size"],
        random_state=params["random_state"],
        stratify=df["target"],
    )

    DATA_DIR.mkdir(exist_ok=True)
    train.to_csv(DATA_DIR / "train.csv", index=False)
    test.to_csv(DATA_DIR / "test.csv", index=False)
    print(f"Données prêtes : {len(train)} lignes train, {len(test)} lignes test")


if __name__ == "__main__":
    main()
