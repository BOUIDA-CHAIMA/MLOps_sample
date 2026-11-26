"""TP5 : simuler des utilisateurs qui appellent l'API, pour remplir Grafana.

Trois modes :
    normal  : des fleurs tirées du vrai jeu Iris (comme à l'entraînement)
    derive  : des fleurs aux pétales anormalement grands (les données "dérivent")
    erreurs : des requêtes invalides (l'API répond 422)

Exemples (l'API doit tourner, voir la partie B du TP) :
    python monitoring/simulate_traffic.py --mode normal --n 300
    python monitoring/simulate_traffic.py --mode derive --n 200
    python monitoring/simulate_traffic.py --mode erreurs --n 30
    python monitoring/simulate_traffic.py --url https://<ton-projet>.vercel.app --n 20
"""
import argparse
import random
import time

import httpx
from sklearn.datasets import load_iris

FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]


def normal_flower(data) -> dict:
    """Une vraie fleur du jeu Iris, avec un petit bruit de mesure (+/- 0,1 cm)."""
    row = random.choice(data)
    return {name: round(max(0.1, float(v) + random.uniform(-0.1, 0.1)), 2)
            for name, v in zip(FEATURES, row)}


def drifted_flower(data) -> dict:
    """Une fleur "bizarre" : pétales beaucoup plus grands que d'habitude.
    Le modèle répond quand même, mais sur des données qu'il n'a jamais vues."""
    flower = normal_flower(data)
    flower["petal_length"] = round(flower["petal_length"] + 2.5, 2)
    flower["petal_width"] = round(flower["petal_width"] + 1.0, 2)
    return flower


def invalid_flower(data) -> dict:
    """Une requête cassée : une mesure négative, refusée par Pydantic (422)."""
    flower = normal_flower(data)
    flower["sepal_length"] = -1
    return flower


MODES = {"normal": normal_flower, "derive": drifted_flower, "erreurs": invalid_flower}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--mode", choices=MODES, default="normal")
    parser.add_argument("--n", type=int, default=200, help="nombre de requêtes")
    parser.add_argument("--pause", type=float, default=0.1, help="secondes entre 2 requêtes")
    args = parser.parse_args()

    data = load_iris().data
    make_flower = MODES[args.mode]
    codes: dict[int, int] = {}

    with httpx.Client(base_url=args.url, timeout=30) as client:
        for i in range(1, args.n + 1):
            r = client.post("/predict", json=make_flower(data))
            codes[r.status_code] = codes.get(r.status_code, 0) + 1
            if i % 50 == 0:
                print(f"{i}/{args.n} requêtes envoyées, codes : {codes}")
            time.sleep(args.pause)

    print(f"Terminé ({args.mode}) : {codes}")


if __name__ == "__main__":
    main()
