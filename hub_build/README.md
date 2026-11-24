---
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

## Résultats (jeu de test, 20% des données)

| Métrique | Valeur |
|----------|--------|
| accuracy | 0.9667 |
| f1_macro | 0.9666 |

## Paramètres

```yaml
# Hyperparamètres et réglages du TP1. On les sort du code pour pouvoir
# les changer sans toucher au script (et plus tard les suivre avec DVC/MLflow).
data:
  test_size: 0.2
  random_state: 42
model:
  C: 1.0
  max_iter: 200```

## Utilisation

```python
import joblib
from huggingface_hub import hf_hub_download

path = hf_hub_download("BOUIDA/iris-classifier", "model.joblib")
bundle = joblib.load(path)
idx = bundle["model"].predict([[5.1, 3.5, 1.4, 0.2]])[0]
print(bundle["target_names"][idx])  # setosa
```

Publié le 2026-11-24.
