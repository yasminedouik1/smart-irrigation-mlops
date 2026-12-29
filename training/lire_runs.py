"""Partie 3 (TP3) : compare les essais et affiche le meilleur.

    python training/lire_runs.py
"""
import mlflow

from train_mlflow import EXPERIENCE, TRACKING_URI


def lire_runs():
    """Essais terminés, triés par cv_f1 décroissant : le meilleur en premier."""
    mlflow.set_tracking_uri(TRACKING_URI)
    runs = mlflow.search_runs(
        experiment_names=[EXPERIENCE],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["metrics.cv_f1 DESC"],
    )
    if runs.empty:
        raise SystemExit("Aucun essai : lancez d'abord training/train_mlflow.py")
    return runs


if __name__ == "__main__":
    runs = lire_runs()
    colonnes = ["tags.mlflow.runName", "params.modele", "metrics.cv_f1",
                "metrics.accuracy", "metrics.f1", "metrics.recall_high"]
    print(runs[colonnes].round(3).to_string(index=False))
    meilleur = runs.iloc[0]
    print("\nMeilleur run :", meilleur["tags.mlflow.runName"],
          "| id :", meilleur["run_id"][:8], "...")
