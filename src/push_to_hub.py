"""TP1 (fin) : publier le modèle sur le Hugging Face Hub, utilisé comme registre.

Prérequis :
    1. Un compte sur https://huggingface.co
    2. Un token en écriture (Settings > Access Tokens > "Write")
    3. Se connecter UNE fois :  hf auth login   (ou variable d'env HF_TOKEN)
       Ne jamais mettre le token dans le code ni dans Git.

Usage :
    python src/train.py
    python src/push_to_hub.py --repo-id <ton-pseudo>/iris-classifier
    python src/push_to_hub.py --repo-id <ton-pseudo>/iris-classifier --dry-run
"""
import argparse
import json
import shutil
from datetime import date
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT / "hub_build"
FILES = ["models/model.joblib", "metrics.json", "params.yaml"]

CARD_TEMPLATE = """---
library_name: sklearn
tags:
  - tabular-classification
  - sklearn
  - mlops-tp
datasets:
  - scikit-learn/iris
metrics:
  - accuracy
  - f1
---

# Iris classifier (TP MLOps)

Pipeline scikit-learn `StandardScaler` + `LogisticRegression` entraîné sur Iris.

## Résultats (jeu de test, {test_pct}% des données)

| Métrique | Valeur |
|----------|--------|
| accuracy | {accuracy} |
| f1_macro | {f1_macro} |

## Paramètres

```yaml
{params}```

## Utilisation

```python
import joblib
from huggingface_hub import hf_hub_download

path = hf_hub_download("{repo_id}", "model.joblib")
bundle = joblib.load(path)
idx = bundle["model"].predict([[5.1, 3.5, 1.4, 0.2]])[0]
print(bundle["target_names"][idx])  # setosa
```

Publié le {today}.
"""


def build(repo_id: str) -> Path:
    missing = [f for f in FILES if not (ROOT / f).exists()]
    if missing:
        raise SystemExit(f"Fichiers manquants {missing} : lance d'abord python src/train.py")

    metrics = json.loads((ROOT / "metrics.json").read_text(encoding="utf-8"))
    params_text = (ROOT / "params.yaml").read_text(encoding="utf-8")
    params = yaml.safe_load(params_text)

    shutil.rmtree(BUILD_DIR, ignore_errors=True)
    BUILD_DIR.mkdir()
    for f in FILES:
        shutil.copy(ROOT / f, BUILD_DIR / Path(f).name)

    card = CARD_TEMPLATE.format(
        repo_id=repo_id,
        test_pct=int(params["data"]["test_size"] * 100),
        accuracy=metrics["accuracy"],
        f1_macro=metrics["f1_macro"],
        params=params_text,
        today=date.today().isoformat(),
    )
    (BUILD_DIR / "README.md").write_text(card, encoding="utf-8")
    return BUILD_DIR


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", required=True, help="ex. pseudo/iris-classifier")
    parser.add_argument("--dry-run", action="store_true", help="prépare sans publier")
    args = parser.parse_args()

    folder = build(args.repo_id)
    print(f"Dossier prêt : {folder} -> {sorted(p.name for p in folder.iterdir())}")
    if args.dry_run:
        print("Dry run : rien n'a été publié.")
        return

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(args.repo_id, repo_type="model", exist_ok=True)
    metrics = json.loads((ROOT / "metrics.json").read_text(encoding="utf-8"))
    commit = api.upload_folder(
        repo_id=args.repo_id,
        folder_path=folder,
        commit_message=f"Nouveau modèle : accuracy={metrics['accuracy']}",
    )
    print(f"Publié : https://huggingface.co/{args.repo_id}")
    print(f"Commit : {commit.oid}")  # identifiant de version, à noter


if __name__ == "__main__":
    main()
