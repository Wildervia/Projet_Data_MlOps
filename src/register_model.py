import json
import mlflow

from src.config import load_config, path
from src.tracking import configure


def main():

    # Chargement de la configuration
    cfg = load_config()

    # Connexion à MLflow
    client = configure(cfg)

    # Récupération du meilleur modèle
    with path("reports/selection.json").open(
        encoding="utf-8"
    ) as file:
        selected = json.load(file)

    model_name = cfg["mlflow"]["model_name"]
    alias = cfg["mlflow"]["alias"]

    # Vérification des versions déjà enregistrées
    versions = client.search_model_versions(
        f"name = '{model_name}'"
    )

    existing = [
        version for version in versions
        if version.run_id == selected["run_id"]
        and version.status == "READY"
    ]

    # Enregistrement du modèle si nécessaire
    if existing:

        model_version = max(
            existing,
            key=lambda v: int(v.version)
        )

    else:

        model_version = mlflow.register_model(
            model_uri=selected["model_uri"],
            name=model_name
        )

    # Attribution de l'alias champion
    client.set_registered_model_alias(
        name=model_name,
        alias=alias,
        version=model_version.version
    )

    # Traçabilité du dataset
    client.set_model_version_tag(
        name=model_name,
        version=model_version.version,
        key="dataset_sha256",
        value=selected["dataset_sha256"]
    )

    print("\n===== MODEL REGISTRY =====")
    print(f"Algorithme : {selected['model']}")
    print(f"Modèle : {model_name}")
    print(f"Version : {model_version.version}")
    print(f"Alias : {alias}")
    print(f"URI : models:/{model_name}@{alias}")


if __name__ == "__main__":
    main()