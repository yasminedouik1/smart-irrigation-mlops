"""Partie 4 (TP4, TP5) : API de prédiction du besoin en irrigation.

Lancement, depuis la racine du dépôt : uvicorn api.app:app --port 8000
Page de test : http://localhost:8000/docs
"""
import os
from typing import Literal

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="API Irrigation")

# Configuration lue dans l'environnement : le même code marche sur le poste,
# dans un conteneur, dans Compose et dans Kubernetes.
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MODEL_URI = os.getenv("MODEL_URI", "models:/irrigation-model@champion")

# Le modèle est chargé une seule fois, au démarrage
mlflow.set_tracking_uri(TRACKING_URI)
model = mlflow.sklearn.load_model(MODEL_URI)
print(f"Modèle chargé depuis : {MODEL_URI}")

MESSAGES = {
    "Low": "Besoin faible : irrigation peu utile",
    "Medium": "Besoin moyen : irrigation à prévoir",
    "High": "Besoin élevé : irrigation prioritaire",
}


class Parcelle(BaseModel):
    """Données attendues. Une valeur invalide renvoie le code 422."""

    # Limites à ajuster avec les plages affichées par training/preparation.py
    Soil_Moisture: float = Field(ge=0, le=100, examples=[15.0])
    Temperature_C: float = Field(ge=-20, le=60, examples=[36.0])
    Rainfall_mm: float = Field(ge=0, le=5000, examples=[5.0])
    Humidity: float = Field(ge=0, le=100, examples=[30.0])
    Wind_Speed_kmh: float = Field(ge=0, le=200, examples=[18.0])
    Crop_Type: str = Field(min_length=1, max_length=50, examples=["Maize"])
    Crop_Growth_Stage: str = Field(min_length=1, max_length=50, examples=["Flowering"])
    Mulching_Used: Literal["Yes", "No"]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(parcelle: Parcelle):
    # Le pipeline du modèle prépare lui-même les données brutes
    ligne = pd.DataFrame([parcelle.model_dump()])
    besoin = str(model.predict(ligne)[0])
    return {"irrigation_need": besoin, "message": MESSAGES[besoin]}
