"""Parties 1 et 3 (TP3) : essai 1, régression logistique suivie par MLflow.

À lancer après training/preparation.py, depuis la racine du dépôt :
    python training/train_mlflow.py
"""
import os

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from preparation import CATEGORIES, CIBLE, DATA, NUMERIQUES

# Par défaut la base locale (TP3) ; http://localhost:5000 pour le serveur Compose (TP5)
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
EXPERIENCE = "irrigation-prediction"


def creer_pipeline(classifieur):
    """Préparation + modèle dans un seul objet.

    Au TP, get_dummies et reindex étaient répétés dans l'entraînement et dans l'API.
    Ici le pipeline les remplace : l'API envoie les données brutes au modèle.
    """
    nombres = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    categories = make_pipeline(
        SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")
    )
    preparation = ColumnTransformer(
        [("nombres", nombres, NUMERIQUES), ("categories", categories, CATEGORIES)]
    )
    return Pipeline([("preparation", preparation), ("modele", classifieur)])


def charger(fichier):
    df = pd.read_csv(DATA / fichier)
    return df[NUMERIQUES + CATEGORIES], df[CIBLE]


def lancer_essai(nom, classifieur, parametres):
    """Entraîne un modèle et enregistre l'essai : paramètres, métriques, modèle."""
    X_train, y_train = charger("train.csv")
    X_test, y_test = charger("test.csv")

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIENCE)

    with mlflow.start_run(run_name=nom):
        pipeline = creer_pipeline(classifieur)
        # cv_f1 est calculé sur le train : c'est lui qui sert à choisir le modèle.
        # Le test reste réservé à l'évaluation finale.
        cv_f1 = cross_val_score(
            pipeline, X_train, y_train, cv=5, scoring="f1_macro"
        ).mean()
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)

        # "macro" : les 3 classes comptent autant, même la plus rare
        macro = {"average": "macro", "zero_division": 0}
        metriques = {
            "cv_f1": cv_f1,
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, **macro),
            "recall": recall_score(y_test, pred, **macro),
            "f1": f1_score(y_test, pred, **macro),
            "recall_high": recall_score(y_test, pred, labels=["High"], **macro),
        }
        mlflow.log_params({"modele": type(classifieur).__name__, **parametres})
        mlflow.log_param("features", ",".join(NUMERIQUES + CATEGORIES))
        mlflow.log_metrics(metriques)
        mlflow.sklearn.log_model(
            pipeline, name="model", serialization_format="cloudpickle"
        )

    print(nom, "->", " | ".join(f"{k} : {v:.3f}" for k, v in metriques.items()))


if __name__ == "__main__":
    # class_weight="balanced" donne plus de poids aux classes rares
    parametres = {"class_weight": "balanced", "max_iter": 1000}
    lancer_essai("essai-1", LogisticRegression(**parametres), parametres)
