"""Partie 4 (TP4) : teste une API déjà lancée (poste, conteneur, Compose, Kubernetes).

    python tests/test_api.py
    python tests/test_api.py http://127.0.0.1:53712
"""
import sys

import requests

PARCELLE = {
    "Soil_Moisture": 15.0, "Temperature_C": 36.0, "Rainfall_mm": 5.0,
    "Humidity": 30.0, "Wind_Speed_kmh": 18.0, "Crop_Type": "Maize",
    "Crop_Growth_Stage": "Flowering", "Mulching_Used": "No",
}


def main(url):
    print("GET /health ->", requests.get(url + "/health", timeout=10).json())

    r = requests.post(url + "/predict", json=PARCELLE, timeout=10)
    print("POST /predict (parcelle sèche) ->", r.status_code, r.json())

    humide = dict(PARCELLE, Soil_Moisture=60.0, Temperature_C=18.0, Humidity=85.0,
                  Rainfall_mm=1500.0, Wind_Speed_kmh=3.0)
    r = requests.post(url + "/predict", json=humide, timeout=10)
    print("POST /predict (parcelle humide) ->", r.status_code, r.json())

    r = requests.post(url + "/predict", json=dict(PARCELLE, Temperature_C="abc"), timeout=10)
    print("POST /predict (Temperature_C='abc') ->", r.status_code)
    print("Message :", r.json()["detail"][0]["msg"])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000")
