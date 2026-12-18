import argparse
import json
import pandas as pd
import mlflow.sklearn

from src.config import load_config, path
from src.preprocess import clean_features
from src.tracking import configure


def main():

    # Chargement de la configuration
    cfg = load_config()

    # Récupération du fichier contenant le logement
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="examples/logement.json",
        help="Chemin du fichier JSON"
    )

    args = parser.parse_args()

    # Connexion à MLflow
    configure(cfg)

    # Récupération du nom et de l'alias
    model_name = cfg["mlflow"]["model_name"]
    alias = cfg["mlflow"]["alias"]

    model_uri = f"models:/{model_name}@{alias}"

    # Chargement du modèle
    print(f"Chargement du modèle : {model_uri}")

    model = mlflow.sklearn.load_model(model_uri)

    # Chargement des caractéristiques du logement
    with path(args.input).open(encoding="utf-8") as file:
        logement = json.load(file)

    # Conversion en DataFrame
    df = pd.DataFrame([logement])

    # Normalisation des variables explicatives
    X = clean_features(df, cfg)

    # Prédiction du prix
    prediction = model.predict(X)[0]

    # Affichage du résultat
    print("\n===== PRÉDICTION AIRBNB LYON =====")

    for key, value in logement.items():
        print(f"{key} : {value}")

    print("-----------------------------------")
    print(f"Prix estimé par nuit : {prediction:.2f} €")
    print("-----------------------------------")


if __name__ == "__main__":
    main()