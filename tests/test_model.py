"""Tests : le pipeline tourne, le modèle existe, prédit juste et dépasse un seuil."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def setup_module():
    # On rejoue les 2 étapes du pipeline pour ne dépendre d'aucun fichier oublié.
    for step in ("prepare.py", "train.py"):
        subprocess.run([sys.executable, str(ROOT / "src" / step)], check=True)


def test_data_files_exist():
    assert (ROOT / "data" / "train.csv").exists()
    assert (ROOT / "data" / "test.csv").exists()


def test_model_file_exists():
    assert (ROOT / "models" / "model.joblib").exists()


def test_accuracy_above_threshold():
    metrics = json.loads((ROOT / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["accuracy"] >= 0.9


def test_predict_setosa():
    from predict import predict
    assert predict([5.1, 3.5, 1.4, 0.2]) == "setosa"
