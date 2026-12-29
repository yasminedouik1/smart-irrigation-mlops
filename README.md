# Irriga : prédire le besoin en irrigation d'une parcelle

Projet MLOps en binôme, École Polytechnique de Sousse, 2026-2027.
Le modèle classe le besoin en irrigation d'une parcelle : **Low**, **Medium** ou **High**.

**Membres :** Hedil Rouatbi, Yasmine Douik

## Données

[Irrigation Water Requirement Prediction](https://www.kaggle.com/datasets/miadul/irrigation-water-requirement-prediction-dataset) (Kaggle) : 10 000 lignes, sans doublon ni valeur manquante.

- **8 entrées :** `Soil_Moisture`, `Temperature_C`, `Rainfall_mm`, `Humidity`, `Wind_Speed_kmh`, `Crop_Type`, `Crop_Growth_Stage`, `Mulching_Used`
- **Cible :** `Irrigation_Need` (Low 58,6 %, Medium 38,0 %, High 3,4 %)
- **Découpage :** 8 000 lignes d'entraînement, 2 000 de test, stratifié sur la cible

## Résultats

| Essai | Modèle | F1 macro (validation croisée) | F1 macro (test) | Accuracy (test) | Rappel High (test) |
|---|---|---|---|---|---|
| essai-1 | Régression logistique | 0,689 | 0,689 | 0,789 | 0,836 |
| **essai-2 (champion)** | **Random Forest** | **0,988** | **0,991** | **0,998** | **0,955** |

Le modèle est choisi sur la validation croisée ; le test sert seulement à l'évaluation finale.
Le F1 macro donne le même poids aux trois classes, même à High, qui est rare.

**Limites :** ces scores très élevés suggèrent des données synthétiques. Ils ne garantissent pas les mêmes performances sur de vraies parcelles.

## La chaîne

```mermaid
flowchart LR
    D[Données] --> E[Entraînement]
    E --> M[MLflow : essais]
    M --> R[Registry : champion]
    R --> C[API dans Docker Compose]
    G[git push] --> T[GitHub Actions et Jenkins : entraînement + tests]
    T --> I[Image Docker]
    I -->|develop| H[GHCR]
    L[Image construite en local] --> K[Kubernetes : Minikube]
```

## Organisation

| Dossier ou fichier | Contenu |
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
| `verifier.py` | contrôle de toutes les étapes |

## Démarrer (Windows PowerShell, Python 3.11)

```powershell
git clone https://github.com/yasminedouik1/smart-irrigation-mlops.git
cd smart-irrigation-mlops
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt

python training/preparation.py
python training/train_mlflow.py
python training/essai_random_forest.py
python training/lire_runs.py
python registry/register_model.py

uvicorn api.app:app --port 8000      # http://localhost:8000/docs
```

Voir les essais sur http://localhost:5000 : `mlflow ui --backend-store-uri sqlite:///mlflow.db`

## Exemple d'appel

Envoyé à `POST /predict` :

```json
{
  "Soil_Moisture": 15.0,
  "Temperature_C": 36.0,
  "Rainfall_mm": 5.0,
  "Humidity": 30.0,
  "Wind_Speed_kmh": 18.0,
  "Crop_Type": "Maize",
  "Crop_Growth_Stage": "Flowering",
  "Mulching_Used": "No"
}
```

Réponse :

```json
{"irrigation_need": "High", "message": "Besoin élevé : irrigation prioritaire"}
```

Une donnée invalide ou manquante renvoie le code 422.

## Tests

```powershell
python ci/entrainer_ci.py        # écrit api/model/, échoue si le F1 macro est sous 0,70
pytest tests/test_ci.py -v       # 16 tests
python verifier.py               # contrôle toutes les étapes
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

## CI/CD

Chaque push sur `develop` ou `projet*` lance l'entraînement, les tests et la construction de l'image. Seule la branche `develop` publie sur GHCR.

| Outil | Fichier | Étiquettes publiées |
|---|---|---|
| GitHub Actions | `.github/workflows/ci.yml` | `latest`, identifiant du commit |
| Jenkins | `Jenkinsfile` | `jenkins-<numéro du build>` |

Démarrer Jenkins (http://localhost:8080), puis le tunnel pour le webhook GitHub :

```powershell
docker compose -f jenkins/docker-compose.yml up -d --build
ngrok http 8080      # adresse du webhook : https://<adresse ngrok>/github-webhook/
```

Le jeton GitHub est enregistré dans Jenkins (identifiant `github-pat`), jamais dans le dépôt.

Lancer l'image publiée (`docker login ghcr.io` d'abord si elle est privée) :

```powershell
docker run --rm -p 8000:8000 ghcr.io/yasminedouik1/irrigation-api:latest
```

## Kubernetes

`api/model/` doit exister (`python ci/entrainer_ci.py`). L'image est construite en local, puis copiée dans Minikube.

```powershell
minikube start --driver=docker --cpus=2 --memory=2200
docker build -f docker/Dockerfile -t irrigation-api:1.0 .
minikube image load irrigation-api:1.0
kubectl create namespace irrigation
kubectl apply -f k8s/
kubectl rollout status deployment/irrigation-api -n irrigation
minikube service irrigation-api -n irrigation --url
```

Dans un second terminal, avec l'adresse affichée : `python tests/test_api.py http://127.0.0.1:PORT`