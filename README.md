# Irriga : prédire le besoin en irrigation d'une parcelle

Projet MLOps en binôme, École Polytechnique de Sousse, 2026-2027.
Le modèle classe le besoin en irrigation d'une parcelle : **Low**, **Medium** ou **High**.

**Membres :** A (à compléter), B (à compléter)

**Données :** [Irrigation Water Requirement Prediction](https://www.kaggle.com/datasets/miadul/irrigation-water-requirement-prediction-dataset) (Kaggle)

## La chaîne

```mermaid
flowchart LR
    D[Données] --> E[Entraînement]
    E --> M[MLflow : essais]
    M --> R[Registry : champion]
    R --> A[API FastAPI]
    A --> C[Docker Compose]
    G[git push] --> T[CI : entraînement + tests]
    T --> I[Image Docker]
    I --> H[GHCR]
    H --> K[Kubernetes]
```

## Organisation

| Dossier | Contenu |
|---|---|
| `data/` | jeu de données |
| `notebooks/` | exploration |
| `training/` | préparation, essais MLflow, comparaison |
| `registry/` | enregistrement, alias, export du modèle |
| `api/` | API FastAPI (`/health`, `/predict`) |
| `tests/` | tests de l'API |
| `ci/`, `.github/`, `Jenkinsfile`, `jenkins/` | CI/CD |
| `docker/` | image de l'API, Compose |
| `k8s/` | manifestes Kubernetes |
| `docs/` | réflexion sur les essais |

## Démarrer (Windows PowerShell, Python 3.11)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt

python training/preparation.py
python training/train_mlflow.py
python training/essai_random_forest.py
python training/lire_runs.py
python registry/register_model.py

uvicorn api.app:app --port 8000      # http://localhost:8000/docs
```

## Tests

```powershell
python ci/entrainer_ci.py
pytest tests/test_ci.py -v
```

## Docker Compose (API + MLflow)

`api/model/` doit exister (`python ci/entrainer_ci.py`).

```powershell
docker compose -f docker/docker-compose.yml up -d --build
```

La première fois, le registry est vide : on y enregistre le champion, puis l'API démarre.

```powershell
$env:MLFLOW_TRACKING_URI = "http://localhost:5000"
python training/train_mlflow.py
python training/essai_random_forest.py
python registry/register_model.py
docker compose -f docker/docker-compose.yml restart api
python tests/test_api.py
Remove-Item Env:MLFLOW_TRACKING_URI
```

## Kubernetes

```powershell
minikube start --driver=docker --cpus=2 --memory=2200
docker build -f docker/Dockerfile -t irrigation-api:1.0 .
minikube image load irrigation-api:1.0
kubectl create namespace irrigation
kubectl apply -f k8s/
kubectl rollout status deployment/irrigation-api -n irrigation
minikube service irrigation-api -n irrigation --url
```
