import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

from src.config import load_config, path, features, write_json


def clean_features(frame, cfg):
    """Sélectionne les variables et normalise leurs types."""

    result = frame[features(cfg)].copy()

    # Conversion des variables numériques
    for col in cfg["data"]["numeric"]:
        result[col] = pd.to_numeric(
            result[col], errors="coerce"
        ).replace([np.inf, -np.inf], np.nan).astype(float)

    # Nettoyage des variables catégorielles
    for col in cfg["data"]["categorical"]:
        result[col] = result[col].map(
            lambda v: str(v).strip()
            if pd.notna(v) and str(v).strip()
            else np.nan
        )

    return result


def main():

    cfg = load_config()

    # Chargement des données
    df = pd.read_csv(path(cfg["data"]["raw"]))

    initial_rows = len(df)
    target = cfg["data"]["target"]

    # Nettoyage de la variable cible
    df[target] = pd.to_numeric(df[target], errors="coerce")

    df = df[
        df[target].notna()
        & np.isfinite(df[target])
        & (df[target] > 0)
    ].copy()

    # Suppression des identifiants dupliqués
    df = df.drop_duplicates(
        subset=cfg["data"]["id"]
    )

    # Sélection des variables explicatives
    data = clean_features(df, cfg)
    data[target] = df[target]

    # Paramètres de séparation
    seed = cfg["split"]["seed"]
    test_size = cfg["split"]["test_size"]
    validation_size = cfg["split"]["validation_size"]

    # Séparation du jeu de test
    remaining, test = train_test_split(
        data,
        test_size=test_size,
        random_state=seed
    )

    # Séparation entraînement / validation
    train, validation = train_test_split(
        remaining,
        test_size=validation_size / (1 - test_size),
        random_state=seed
    )

    # Enregistrement des trois datasets
    train.to_csv(
        path(cfg["data"]["train"]), index=False
    )

    validation.to_csv(
        path(cfg["data"]["validation"]), index=False
    )

    test.to_csv(
        path(cfg["data"]["test"]), index=False
    )

    # Rapport du prétraitement
    summary = {
        "lignes_initiales": initial_rows,
        "lignes_supprimees": initial_rows - len(data),
        "lignes_retenues": len(data),
        "train": len(train),
        "validation": len(validation),
        "test": len(test)
    }

    write_json("reports/preprocessing.json", summary)

    print("\n===== PRÉTRAITEMENT TERMINÉ =====")

    for key, value in summary.items():
        print(f"{key} : {value}")


if __name__ == "__main__":
    main()