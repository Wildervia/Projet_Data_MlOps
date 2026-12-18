import hashlib
import joblib
import pandas as pd
import mlflow
import mlflow.sklearn

from mlflow.models import infer_signature

from src.config import load_config, path, write_json
from src.preprocess import clean_features
from src.modeling import make_pipeline
from src.evaluate import regression_metrics, save_diagnostics
from src.tracking import configure


def load_split(cfg, name):
    """Charge un jeu de données et sépare X et y."""

    df = pd.read_csv(path(cfg["data"][name]))

    X = clean_features(df, cfg)
    y = df[cfg["data"]["target"]]

    return X, y


def main():

    # Chargement de la configuration
    cfg = load_config()

    # Initialisation de MLflow
    configure(cfg, create_experiment=True)

    # Chargement des données
    X_train, y_train = load_split(cfg, "train")
    X_val, y_val = load_split(cfg, "validation")
    X_test, y_test = load_split(cfg, "test")

    # Empreinte du dataset pour la traçabilité
    dataset_hash = hashlib.sha256(
        path(cfg["data"]["raw"]).read_bytes()
    ).hexdigest()

    # Stockage des résultats
    results = []
    pipelines = {}

    diagnostics = path("reports/evaluation")
    diagnostics.mkdir(parents=True, exist_ok=True)

    # Entraînement des différents modèles
    for name in cfg["training"]["models"]:

        print(f"\n===== ENTRAÎNEMENT : {name} =====")

        pipeline = make_pipeline(name, cfg)

        with mlflow.start_run(run_name=name) as run:

            # Enregistrement des paramètres
            mlflow.log_params({
                "algorithm": name,
                "random_state": cfg["split"]["seed"],
                "train_rows": len(X_train),
                "validation_rows": len(X_val),
                "test_rows": len(X_test)
            })

            mlflow.log_params(
                cfg["training"]["models"][name]
            )

            # Traçabilité des données
            mlflow.set_tag("dataset_sha256", dataset_hash)

            # Entraînement
            pipeline.fit(X_train, y_train)

            # Prédictions sur la validation
            predictions = pipeline.predict(X_val)

            # Calcul des métriques
            metrics = regression_metrics(
                y_val, predictions
            )

            # Enregistrement des métriques
            mlflow.log_metrics({
                f"val_{key}": value
                for key, value in metrics.items()
            })

            # Génération des graphiques et prédictions
            save_diagnostics(
                y_val,
                predictions,
                diagnostics,
                f"validation_{name}"
            )

            # Enregistrement des artefacts
            mlflow.log_artifact(str(path("params.yaml")))

            mlflow.log_artifact(
                str(path("requirements.txt"))
            )

            mlflow.log_artifact(
                str(path("reports/preprocessing.json"))
            )

            for artifact in diagnostics.glob(
                f"validation_{name}_*"
            ):
                mlflow.log_artifact(
                    str(artifact),
                    artifact_path="evaluation"
                )

            # Sauvegarde des scripts utilisés
            for source in path("src").glob("*.py"):
                mlflow.log_artifact(
                    str(source),
                    artifact_path="source"
                )

            # Signature du modèle
            signature = infer_signature(
                X_train,
                pipeline.predict(X_train)
            )

            # Enregistrement du modèle dans MLflow
            model_info = mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                serialization_format="skops",
                skops_trusted_types=[
                    "numpy.dtype",
                    "sklearn.tree._tree.Tree"
                ],
                signature=signature,
                input_example=X_train.head(5)
            )

            # Conservation des résultats
            results.append({
                "model": name,
                "run_id": run.info.run_id,
                "model_uri": model_info.model_uri,
                **metrics
            })

            pipelines[name] = pipeline

            print(f"MAE  : {metrics['mae']:.2f} €")
            print(f"RMSE : {metrics['rmse']:.2f} €")
            print(f"R²   : {metrics['r2']:.4f}")

    # Sélection du meilleur modèle sur la validation
    metric = cfg["training"]["selection_metric"]

    best = min(
        results,
        key=lambda row: (
            -row[metric] if metric == "r2"
            else row[metric]
        )
    )

    best_model = pipelines[best["model"]]

    print("\n===== MEILLEUR MODÈLE =====")
    print(best["model"])

    # Évaluation finale sur le jeu de test
    test_predictions = best_model.predict(X_test)

    test_metrics = regression_metrics(
        y_test,
        test_predictions
    )

    print("\n===== RÉSULTATS SUR LE TEST =====")

    for key, value in test_metrics.items():
        print(f"{key} : {value:.4f}")

    # Graphiques sur le jeu de test
    save_diagnostics(
        y_test,
        test_predictions,
        diagnostics,
        "test_champion"
    )

    # Tableau comparatif des modèles
    pd.DataFrame(results).to_csv(
        diagnostics / "comparaison_validation.csv",
        index=False
    )

    # Sauvegarde des résultats
    write_json("reports/metrics.json", {
        "selection_metric": metric,
        "winner": best["model"],
        "validation": {
            row["model"]: {
                k: row[k] for k in ("mae", "rmse", "r2")
            }
            for row in results
        },
        "test": test_metrics
    })

    write_json("reports/selection.json", {
        **best,
        "dataset_sha256": dataset_hash
    })

    # Sauvegarde locale du meilleur pipeline
    joblib.dump(
        best_model,
        path("models/champion.joblib")
    )

    # Compléter le run du meilleur modèle
    with mlflow.start_run(run_id=best["run_id"]):

        mlflow.set_tag("selected", "true")

        mlflow.log_metrics({
            f"test_{key}": value
            for key, value in test_metrics.items()
        })

        mlflow.log_artifact(
            str(path("reports/metrics.json"))
        )

        mlflow.log_artifact(
            str(diagnostics / "comparaison_validation.csv")
        )

        for artifact in diagnostics.glob("test_champion_*"):
            mlflow.log_artifact(
                str(artifact),
                artifact_path="evaluation"
            )

    print("\nEntraînement terminé avec succès.")


if __name__ == "__main__":
    main()