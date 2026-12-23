# XIPredict - AI-Powered Cyber Threat Prediction

    pip install -r requirements.txt
    streamlit run app.py

Python 3.10+. Le premier lancement entraîne les cinq modèles (mis en cache ensuite).

- `dataset.csv` : échantillon de 5 000 lignes par fichier source (random_state=42), comme dans le notebook ; 50 000 lignes, 11 classes (Normal + 10 attaques).
- Identifiants : `.streamlit/secrets.toml` (mot de passe haché). Ne pas publier ce fichier.
- Historique : `prediction_history.csv`, créé à la première prédiction.
- Niveau de risque : règle applicative. SVM et régression linéaire n'affichent pas de score de confiance.
- Dataset Upload : mêmes colonnes que dataset.csv ; le dataset importé reste actif pendant la session.
