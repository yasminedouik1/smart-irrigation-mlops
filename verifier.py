"""Vérifie les étapes déjà présentes dans le dépôt.

À lancer depuis la racine du dépôt, venv activé :
    python verifier.py            # toutes les étapes sauf la construction Docker
    python verifier.py --docker   # construit aussi l'image (Docker doit être démarré)

Les scripts tournent dans une copie temporaire : vos fichiers et vos essais
MLflow ne sont pas modifiés.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

RACINE = Path(__file__).resolve().parent
PY = sys.executable
sys.stdout.reconfigure(encoding="utf-8")


def lancer(*commande):
    """Lance une commande dans la copie ; renvoie l'erreur, ou None si tout va bien."""
    env = {k: v for k, v in os.environ.items()
           if k not in ("MLFLOW_TRACKING_URI", "MODEL_URI")}
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    try:
        r = subprocess.run(commande, cwd=COPIE, env=env, capture_output=True,
                           text=True, encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return f"commande introuvable : {commande[0]}"
    if r.returncode:
        lignes = (r.stdout + r.stderr).strip().splitlines()
        return "\n".join(lignes[-6:]) or "échec sans message"


def scripts(*chemins):
    for chemin in chemins:
        erreur = lancer(PY, chemin)
        if erreur:
            return f"{chemin}\n{erreur}"


def notebook():
    nb = json.loads((COPIE / "notebooks/exploration.ipynb").read_text("utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    if not all(c.get("execution_count") for c in code):
        return "des cellules n'ont pas été exécutées (exécutez tout, puis enregistrez)"
    if "À compléter" in "".join("".join(c["source"]) for c in nb["cells"]):
        return "il reste des réponses « À compléter »"


def contient(fichier, mots):
    texte = (COPIE / fichier).read_text("utf-8")
    absents = [m for m in mots if m not in texte]
    return f"absent de {fichier} : {absents}" if absents else None


def kubernetes():
    import yaml
    lire = lambda nom: yaml.safe_load((COPIE / "k8s" / nom).read_text("utf-8"))
    config, dep, service = map(lire, ("configmap.yaml", "deployment.yaml", "service.yaml"))
    pod = dep["spec"]["template"]
    ref = pod["spec"]["containers"][0]["envFrom"][0]["configMapRef"]["name"]
    if ref != config["metadata"]["name"]:
        return "le Deployment ne pointe pas vers le bon ConfigMap"
    if service["spec"]["selector"] != pod["metadata"]["labels"]:
        return "le selector du Service ne correspond pas au label des Pods"
    if len({o["metadata"]["namespace"] for o in (config, dep, service)}) > 1:
        return "les trois fichiers n'ont pas le même namespace"


# (étape, description, fichiers nécessaires, étapes préalables, contrôle)
ETAPES = [
    ("A1", "Préparation des données", ["data/irrigation.csv", "training/preparation.py"], [],
     lambda: scripts("training/preparation.py")),
    ("B2", "Notebook d'exploration", ["notebooks/exploration.ipynb"], [], notebook),
    ("A2", "Essai 1 dans MLflow", ["training/train_mlflow.py", "training/lire_runs.py"], ["A1"],
     lambda: scripts("training/train_mlflow.py", "training/lire_runs.py")),
    ("B3", "Essai 2 dans MLflow", ["training/essai_random_forest.py"], ["A2"],
     lambda: scripts("training/essai_random_forest.py", "training/lire_runs.py")),
    ("A3", "Registry et entraînement CI",
     ["registry/register_model.py", "registry/exporter_modele.py", "ci/entrainer_ci.py"], ["B3"],
     lambda: scripts("registry/register_model.py", "registry/load_champion.py",
                     "registry/exporter_modele.py", "ci/entrainer_ci.py")),
    ("B4", "API et tests", ["api/app.py", "tests/test_ci.py"], ["A3"],
     lambda: lancer(PY, "-m", "pytest", "tests/test_ci.py", "-q")),
    ("B5", "Image Docker", ["docker/Dockerfile", ".dockerignore"], ["B4"],
     lambda: lancer("docker", "build", "-f", "docker/Dockerfile", "-t", "irrigation-api:verif", ".")),
    ("A4", "Docker Compose (syntaxe)", ["docker/docker-compose.yml"], [],
     lambda: lancer("docker", "compose", "-f", "docker/docker-compose.yml", "config", "-q")),
    ("B6", "GitHub Actions (contenu)", [".github/workflows/ci.yml"], [],
     lambda: contient(".github/workflows/ci.yml",
                      ["ci/entrainer_ci.py", "tests/test_ci.py", "needs: tests", "docker push"])),
    ("A5", "Jenkinsfile (contenu)", ["Jenkinsfile", "jenkins/Dockerfile"], [],
     lambda: contient("Jenkinsfile", ["Installer", "Entrainer", "Tests", "Image Docker", "Publier"])),
    ("A6+B7", "Kubernetes (cohérence)",
     ["k8s/configmap.yaml", "k8s/deployment.yaml", "k8s/service.yaml"], [], kubernetes),
]

if __name__ == "__main__":
    dossier = tempfile.mkdtemp()
    COPIE = Path(dossier) / "copie"
    shutil.copytree(RACINE, COPIE, ignore=shutil.ignore_patterns(
        "venv", ".venv", ".git", "mlruns", "mlflow.db", "__pycache__", "model"))
    reussies, echecs = set(), 0
    for nom, description, fichiers, avant, controle in ETAPES:
        absents = [f for f in fichiers if not (RACINE / f).exists()]
        bloquants = [e for e in avant if e not in reussies]
        if absents:
            etat, detail = "PAS ENCORE", f"manque {absents[0]}"
        elif bloquants:
            etat, detail = "EN ATTENTE", f"de {', '.join(bloquants)}"
        elif nom == "B5" and "--docker" not in sys.argv:
            etat, detail = "NON TESTÉ", "relancez avec --docker"
        else:
            detail = controle()
            etat = "ÉCHEC" if detail else "OK"
            echecs += bool(detail)
            if not detail:
                reussies.add(nom)
        print(f"{nom:<6} {description:<30} {etat}", flush=True)
        if detail:
            print("       " + detail.replace("\n", "\n       "))
    shutil.rmtree(dossier, ignore_errors=True)
    sys.exit(1 if echecs else 0)
