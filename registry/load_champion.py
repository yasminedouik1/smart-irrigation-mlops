"""Partie 4 (TP4) : recharge le champion par son alias et fait une prédiction.

    python registry/load_champion.py
"""
import mlflow
import pandas as pd

from register_model import ALIAS, NOM_MODELE
from train_mlflow import TRACKING_URI

mlflow.set_tracking_uri(TRACKING_URI)
model = mlflow.sklearn.load_model(f"models:/{NOM_MODELE}@{ALIAS}")
print("Modèle chargé :", type(model.named_steps["modele"]).__name__)

parcelle = pd.DataFrame([{
    "Soil_Moisture": 15.0, "Temperature_C": 36.0, "Rainfall_mm": 5.0,
    "Humidity": 30.0, "Wind_Speed_kmh": 18.0, "Crop_Type": "Maize",
    "Crop_Growth_Stage": "Flowering", "Mulching_Used": "No",
}])
print("Besoin en irrigation ->", model.predict(parcelle)[0])
