# Construction, depuis la racine du dépôt (api/model/ doit exister) :
#   docker build -f docker/Dockerfile -t irrigation-api:1.0 .
FROM python:3.11-slim

WORKDIR /app

# Les bibliothèques d'abord : couche gardée en cache si seul le code change
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Le code et le modèle ensuite
COPY api/__init__.py api/app.py api/
COPY api/model/ api/model/

# Par défaut, l'API charge le modèle placé dans l'image
ENV MODEL_URI=api/model

EXPOSE 8000

# 0.0.0.0 : joignable depuis l'extérieur du conteneur
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
