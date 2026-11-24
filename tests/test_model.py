"""Premiers tests : le modèle existe, prédit correctement et dépasse un seuil."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def setup_module():
    # On ré-entraîne pour que le test ne dépende pas d'un fichier oublié.
    subprocess.run([sys.executable, str(ROOT / "src" / "train.py")], check=True)


def test_model_file_exists():
    assert (ROOT / "models" / "model.joblib").exists()


def test_accuracy_above_threshold():
    metrics = json.loads((ROOT / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["accuracy"] >= 0.9


def test_predict_setosa():
    from predict import predict
    assert predict([5.1, 3.5, 1.4, 0.2]) == "setosa"