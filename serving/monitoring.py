"""TP5 : les métriques de l'API, au format Prometheus.

Une *métrique*, c'est un nombre qui évolue dans le temps et qu'on surveille.
Prometheus vient lire ces nombres régulièrement sur l'URL /metrics de l'API.

On utilise 3 types de métriques de la bibliothèque prometheus_client :
    Counter   : un compteur qui ne fait que monter (nombre de prédictions, d'erreurs)
    Histogram : range des durées dans des "seaux" (latence)
    Gauge     : une valeur qui monte ET descend (score de dérive)
"""
import json
from collections import deque
from pathlib import Path

from prometheus_client import Counter, Gauge, Histogram, Info

FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]

# Statistiques des données d'entraînement (moyenne, écart-type de chaque mesure),
# générées par src/make_reference_stats.py. C'est la "référence" pour la dérive.
REFERENCE_PATH = Path(__file__).resolve().parent / "reference_stats.json"
REFERENCE = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))

# Taille de la fenêtre glissante : on compare les 50 dernières requêtes à la référence.
WINDOW_SIZE = 50

# ---------------------------------------------------------------- les métriques
HTTP_REQUESTS = Counter(
    "iris_http_requests",                     # prometheus_client ajoute "_total"
    "Nombre de requêtes HTTP reçues",
    ["endpoint", "status"],                   # étiquettes (labels) pour filtrer
)
PREDICTIONS = Counter(
    "iris_predictions",
    "Nombre de prédictions, par espèce prédite",
    ["species"],
)
LATENCY = Histogram(
    "iris_prediction_latency_seconds",
    "Durée d'une prédiction (en secondes)",
    buckets=[0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
)
DRIFT = Gauge(
    "iris_feature_drift_zscore",
    "Écart entre la moyenne récente d'une mesure et celle de l'entraînement, "
    "en nombre d'écarts-types",
    ["feature"],
)
MODEL_INFO = Info("iris_model", "Version du modèle servi")

# Une "deque" est une liste qui garde au plus WINDOW_SIZE éléments :
# quand elle est pleine, l'élément le plus ancien sort tout seul.
_recent = {name: deque(maxlen=WINDOW_SIZE) for name in FEATURES}


def record_prediction(features: dict, species: str, duration_s: float) -> None:
    """Appelée après chaque prédiction réussie : met à jour toutes les métriques."""
    PREDICTIONS.labels(species=species).inc()
    LATENCY.observe(duration_s)
    for name in FEATURES:
        _recent[name].append(features[name])
        update_drift(name)


def update_drift(name: str) -> None:
    """z-score = (moyenne récente - moyenne d'entraînement) / écart-type d'entraînement.

    Proche de 0 : les fleurs reçues ressemblent à celles de l'entraînement.
    Au-delà de 2 (ou en dessous de -2) : les données ont probablement dérivé.
    """
    values = _recent[name]
    recent_mean = sum(values) / len(values)
    ref = REFERENCE[name]
    DRIFT.labels(feature=name).set(round((recent_mean - ref["mean"]) / ref["std"], 3))


def reset_window() -> None:
    """Vide la fenêtre glissante (utile pour les tests)."""
    for values in _recent.values():
        values.clear()
