"""Partie 1 : nettoie les données et crée les jeux train et test.

Entrée  : data/irrigation.csv
Sorties : data/train.csv et data/test.csv
Lancement, depuis la racine du dépôt : python training/preparation.py
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA = Path(__file__).resolve().parent.parent / "data"

NUMERIQUES = [
    "Soil_Moisture",
    "Temperature_C",
    "Rainfall_mm",
    "Humidity",
    "Wind_Speed_kmh",
]
CATEGORIES = ["Crop_Type", "Crop_Growth_Stage", "Mulching_Used"]
CIBLE = "Irrigation_Need"
CLASSES = ["Low", "Medium", "High"]


def nettoyer(df):
    colonnes = NUMERIQUES + CATEGORIES + [CIBLE]
    absentes = [c for c in colonnes if c not in df.columns]
    if absentes:
        raise ValueError(
            f"Colonnes absentes : {absentes}\nColonnes du fichier : {list(df.columns)}"
        )

    # Doublons cherchés sur toutes les colonnes, avant d'en retirer
    df = df.drop_duplicates()[colonnes].copy()
    for colonne in CATEGORIES + [CIBLE]:
        df[colonne] = df[colonne].astype("string").str.strip()

    # Sans réponse connue, une ligne ne sert ni à apprendre ni à évaluer.
    # Les autres valeurs manquantes seront remplies dans le pipeline d'entraînement,
    # à partir du train seulement, pour éviter une fuite de données.
    df = df.dropna(subset=[CIBLE])

    inconnues = set(df[CIBLE]) - set(CLASSES)
    if inconnues:
        raise ValueError(f"Classes inattendues : {inconnues}")
    return df


def main():
    brut = pd.read_csv(DATA / "irrigation.csv")
    propre = nettoyer(brut)

    # stratify garde la même proportion de chaque classe dans train et test
    train, test = train_test_split(
        propre, test_size=0.2, stratify=propre[CIBLE], random_state=42
    )
    train.to_csv(DATA / "train.csv", index=False)
    test.to_csv(DATA / "test.csv", index=False)

    print(f"Lignes : {len(brut)} brutes, {len(propre)} propres")
    print(f"Train : {len(train)} | Test : {len(test)}")
    print("\nValeurs manquantes :", int(propre.isna().sum().sum()))
    print("\nRépartition des classes (%) :")
    print((propre[CIBLE].value_counts(normalize=True) * 100).round(1).to_string())
    print("\nPlages des colonnes numériques :")
    print(propre[NUMERIQUES].agg(["min", "max"]).T.to_string())
    print("\nValeurs des catégories :")
    for colonne in CATEGORIES:
        print(f"  {colonne} : {sorted(propre[colonne].dropna().unique())}")


if __name__ == "__main__":
    main()
