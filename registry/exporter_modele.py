"""Partie 5 (TP5) : exporte le champion dans api/model/, copié dans l'image Docker.

    python registry/exporter_modele.py
"""
import shutil

import mlflow

from register_model import ALIAS, NOM_MODELE
from train_mlflow import TRACKING_URI

mlflow.set_tracking_uri(TRACKING_URI)
model = mlflow.sklearn.load_model(f"models:/{NOM_MODELE}@{ALIAS}")

# save_model refuse d'écrire dans un dossier non vide
shutil.rmtree("api/model", ignore_errors=True)
mlflow.sklearn.save_model(model, "api/model", serialization_format="cloudpickle")
print("Champion exporté dans le dossier api/model/")
