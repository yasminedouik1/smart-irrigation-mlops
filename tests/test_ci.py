"""Parties 4 et 6 (TP6) : tests automatiques, sans serveur.

Le dossier api/model/ doit exister : python ci/entrainer_ci.py
Lancement : pytest tests/test_ci.py -v
"""
import os

# app.py lit MODEL_URI au moment de l'import : à définir avant
os.environ["MODEL_URI"] = "api/model"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from api.app import app  # noqa: E402

client = TestClient(app)

PARCELLE = {
    "Soil_Moisture": 15.0, "Temperature_C": 36.0, "Rainfall_mm": 5.0,
    "Humidity": 30.0, "Wind_Speed_kmh": 18.0, "Crop_Type": "Maize",
    "Crop_Growth_Stage": "Flowering", "Mulching_Used": "No",
}


def test_health():
    reponse = client.get("/health")
    assert reponse.status_code == 200
    assert reponse.json() == {"status": "ok"}


def test_prediction_valide():
    reponse = client.post("/predict", json=PARCELLE)
    assert reponse.status_code == 200
    assert reponse.json()["irrigation_need"] in {"Low", "Medium", "High"}


def test_culture_inconnue_acceptee():
    reponse = client.post("/predict", json=dict(PARCELLE, Crop_Type="Culture inconnue"))
    assert reponse.status_code == 200


@pytest.mark.parametrize(
    "colonne, valeur",
    [("Temperature_C", "abc"), ("Humidity", 150), ("Rainfall_mm", -1),
     ("Mulching_Used", "Peut-être"), ("Crop_Type", "")],
)
def test_donnee_invalide_refusee(colonne, valeur):
    reponse = client.post("/predict", json=dict(PARCELLE, **{colonne: valeur}))
    assert reponse.status_code == 422


@pytest.mark.parametrize("colonne", PARCELLE)
def test_colonne_manquante_refusee(colonne):
    incomplet = {c: v for c, v in PARCELLE.items() if c != colonne}
    assert client.post("/predict", json=incomplet).status_code == 422
