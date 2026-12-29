"""Partie 4 (TP4) : enregistre le meilleur essai et pose l'alias « champion ».

    python registry/register_model.py
"""
import sys
from pathlib import Path

import mlflow
from mlflow import MlflowClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))
from lire_runs import lire_runs  # noqa: E402

NOM_MODELE = "irrigation-model"
ALIAS = "champion"

if __name__ == "__main__":
    best = lire_runs().iloc[0]
    print("Meilleur run :", best["tags.mlflow.runName"], "| id :", best["run_id"][:8], "...")

    version = mlflow.register_model(f"runs:/{best['run_id']}/model", NOM_MODELE).version
    MlflowClient().set_registered_model_alias(NOM_MODELE, ALIAS, version)
    print(f"Alias '{ALIAS}' -> {NOM_MODELE} version {version}")
