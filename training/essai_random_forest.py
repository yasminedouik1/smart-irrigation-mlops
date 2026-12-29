"""Partie 3 (TP3) : essai 2, une Random Forest suivie par MLflow.

    python training/essai_random_forest.py
"""
from sklearn.ensemble import RandomForestClassifier

from train_mlflow import lancer_essai

# Aussi utilisés par ci/entrainer_ci.py, pour que la CI produise le même modèle
PARAMETRES = {
    "n_estimators": 100,
    "max_depth": 12,
    "min_samples_leaf": 2,
    "class_weight": "balanced",
    "random_state": 42,
}

if __name__ == "__main__":
    lancer_essai("essai-2", RandomForestClassifier(**PARAMETRES), PARAMETRES)
