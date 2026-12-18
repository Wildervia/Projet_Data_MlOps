import mlflow
from mlflow import MlflowClient

from src.config import path


def configure(cfg, create_experiment=False):

    # Récupération des paramètres MLflow
    settings = cfg["mlflow"]

    # Création du dossier de stockage
    store = path(settings["store"])
    store.mkdir(parents=True, exist_ok=True)

    # Configuration de la base SQLite
    db = (store / "mlflow.db").as_posix()
    uri = f"sqlite:///{db}"

    # Configuration du Tracking et du Model Registry
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)

    client = MlflowClient()

    # Création de l'expérience si nécessaire
    if create_experiment:

        experiment = client.get_experiment_by_name(
            settings["experiment"]
        )

        if experiment is None:

            artifacts = store / "artifacts"
            artifacts.mkdir(exist_ok=True)

            client.create_experiment(
                settings["experiment"],
                artifact_location=artifacts.as_uri()
            )

        mlflow.set_experiment(settings["experiment"])

    return client