"""TP3 + TP5 : servir le modèle Iris avec FastAPI, et le surveiller.

TP5 : l'API expose maintenant ses métriques sur /metrics (format Prometheus).
Les métriques elles-mêmes sont définies dans monitoring.py.

Le modèle n'est PAS dans le code : il est téléchargé depuis le Hugging Face Hub
(notre registre de modèles) au premier appel, puis gardé en mémoire.

Variables d'environnement (configurables dans Vercel, sans toucher au code) :
    HF_REPO_ID      dépôt du modèle sur le Hub      (défaut : BOUIDA/iris-classifier)
    MODEL_REVISION  version à servir : branche ou id de commit (défaut : main)
    HF_TOKEN        seulement si le dépôt du modèle est privé
    MODEL_PATH      chemin d'un model.joblib local (tests, développement)
"""
import os
import tempfile
import time
from functools import lru_cache

import joblib
from fastapi import FastAPI, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

import monitoring

HF_REPO_ID = os.getenv("HF_REPO_ID", "BOUIDA/iris-classifier")
MODEL_REVISION = os.getenv("MODEL_REVISION", "main")

app = FastAPI(
    title="Iris classifier API",
    description="TP3 MLOps : prédiction de l'espèce d'une fleur d'iris.",
    version="1.1.0",
)
monitoring.MODEL_INFO.info({"repo": HF_REPO_ID, "revision": MODEL_REVISION})

# Les seules adresses qu'on compte une par une. Le reste (fautes de frappe,
# robots...) est rangé dans "autre" pour ne pas créer des milliers d'étiquettes.
KNOWN_ENDPOINTS = {"/", "/health", "/predict", "/metrics"}


@app.middleware("http")
async def count_requests(request: Request, call_next):
    """Un middleware s'exécute autour de CHAQUE requête : on compte le code de
    réponse (200 = OK, 422 = entrée invalide, 500 = erreur du serveur...)."""
    endpoint = request.url.path if request.url.path in KNOWN_ENDPOINTS else "autre"
    try:
        response = await call_next(request)
    except Exception:
        monitoring.HTTP_REQUESTS.labels(endpoint=endpoint, status="500").inc()
        raise
    monitoring.HTTP_REQUESTS.labels(endpoint=endpoint, status=str(response.status_code)).inc()
    return response


class IrisFeatures(BaseModel):
    """Les 4 mesures d'une fleur, en cm. Pydantic refuse les valeurs invalides."""

    sepal_length: float = Field(..., gt=0, le=20, examples=[5.1])
    sepal_width: float = Field(..., gt=0, le=20, examples=[3.5])
    petal_length: float = Field(..., gt=0, le=20, examples=[1.4])
    petal_width: float = Field(..., gt=0, le=20, examples=[0.2])


class Prediction(BaseModel):
    species: str
    probabilities: dict[str, float]
    model_version: str
    latency_ms: float


@lru_cache(maxsize=1)
def load_model() -> dict:
    """Charge le modèle une seule fois par instance (lru_cache)."""
    local_path = os.getenv("MODEL_PATH")
    if local_path:
        return joblib.load(local_path)

    # Sur Vercel, seul le dossier temporaire est accessible en écriture.
    os.environ.setdefault("HF_HOME", os.path.join(tempfile.gettempdir(), "hf"))
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename="model.joblib",
        revision=MODEL_REVISION,
    )
    return joblib.load(path)


@app.get("/")
def root() -> dict:
    return {
        "message": "Iris classifier API. Documentation interactive : /docs",
        "model": HF_REPO_ID,
        "revision": MODEL_REVISION,
    }


@app.get("/health")
def health() -> dict:
    """Vérifie que le service tourne ET que le modèle se charge."""
    load_model()
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(features: IrisFeatures) -> Prediction:
    start = time.perf_counter()
    bundle = load_model()
    model, names = bundle["model"], bundle["target_names"]

    x = [[
        features.sepal_length,
        features.sepal_width,
        features.petal_length,
        features.petal_width,
    ]]
    probas = model.predict_proba(x)[0]
    best = int(probas.argmax())
    duration = time.perf_counter() - start

    # TP5 : on enregistre l'espèce prédite, la durée et les mesures reçues.
    monitoring.record_prediction(features.model_dump(), names[best], duration)

    return Prediction(
        species=names[best],
        probabilities={n: round(float(p), 4) for n, p in zip(names, probas)},
        model_version=f"{HF_REPO_ID}@{MODEL_REVISION}",
        latency_ms=round(duration * 1000, 2),
    )


@app.get("/metrics")
def metrics() -> Response:
    """Prometheus vient lire cette page toutes les 5 secondes (texte brut)."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
