"""Partie 4 (TP4) : déplace l'alias « champion » vers une autre version.

Exemple, pour revenir à la version 1 : python registry/deplacer_alias.py 1
"""
import sys

import mlflow
from mlflow import MlflowClient

from register_model import ALIAS, NOM_MODELE
from train_mlflow import TRACKING_URI

if len(sys.argv) != 2:
    raise SystemExit("Usage : python registry/deplacer_alias.py <version>")

mlflow.set_tracking_uri(TRACKING_URI)
client = MlflowClient()
print("Avant : version", client.get_model_version_by_alias(NOM_MODELE, ALIAS).version)
client.set_registered_model_alias(NOM_MODELE, ALIAS, sys.argv[1])
print("Après : version", client.get_model_version_by_alias(NOM_MODELE, ALIAS).version)
