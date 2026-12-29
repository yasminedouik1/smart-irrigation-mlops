"""Partie 6 (TP6) : entraîne le modèle dans le pipeline, sans serveur MLflow.

Écrit api/model/, qui n'est pas dans Git. Échoue si le F1 est sous le seuil.
    python ci/entrainer_ci.py
"""
import shutil
import sys
from pathlib import Path

import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))
import preparation  # noqa: E402
from essai_random_forest import PARAMETRES  # noqa: E402
from train_mlflow import charger, creer_pipeline  # noqa: E402

SEUIL_F1 = 0.70  # à ajuster selon vos résultats

if __name__ == "__main__":
    preparation.main()
    X_train, y_train = charger("train.csv")
    X_test, y_test = charger("test.csv")

    modele = creer_pipeline(RandomForestClassifier(**PARAMETRES))
    modele.fit(X_train, y_train)

    f1 = f1_score(y_test, modele.predict(X_test), average="macro")
    print(f"\nF1 macro : {f1:.3f} (seuil : {SEUIL_F1})")
    if f1 < SEUIL_F1:
        raise SystemExit("Échec : le modèle est sous le seuil.")

    # save_model refuse d'écrire dans un dossier non vide
    shutil.rmtree("api/model", ignore_errors=True)
    mlflow.sklearn.save_model(modele, "api/model", serialization_format="cloudpickle")
    print("Modèle entraîné et écrit dans le dossier api/model/")
