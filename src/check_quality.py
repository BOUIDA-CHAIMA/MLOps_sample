"""TP4 : porte de qualité (quality gate).

Lit metrics.json et ÉCHOUE (code de sortie 1) si le modèle est sous le seuil.
Dans GitHub Actions, un code de sortie différent de 0 met la CI en rouge,
ce qui bloque le déploiement.

Usage :
    python src/check_quality.py --min-accuracy 0.9
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-accuracy", type=float, default=0.9)
    args = parser.parse_args()

    metrics = json.loads((ROOT / "metrics.json").read_text(encoding="utf-8"))
    accuracy = metrics["accuracy"]

    if accuracy < args.min_accuracy:
        print(f"ÉCHEC : accuracy {accuracy} < seuil {args.min_accuracy}. Déploiement bloqué.")
        return 1
    print(f"OK : accuracy {accuracy} >= seuil {args.min_accuracy}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
