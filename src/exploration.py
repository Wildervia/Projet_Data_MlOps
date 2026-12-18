import pandas as pd
import matplotlib.pyplot as plt

from src.config import load_config, path


def main():

    # Chargement de la configuration
    cfg = load_config()

    # Chargement du dataset
    df = pd.read_csv(path(cfg["data"]["raw"]))

    # Dimensions du dataset
    print("\n===== DIMENSIONS DU DATASET =====")
    print(f"Nombre de lignes : {df.shape[0]}")
    print(f"Nombre de colonnes : {df.shape[1]}")

    # Aperçu des données
    print("\n===== APERÇU DES DONNÉES =====")
    print(df.head())

    # Types des variables
    print("\n===== TYPES DES VARIABLES =====")
    print(df.dtypes)

    # Valeurs manquantes
    print("\n===== VALEURS MANQUANTES =====")
    missing = pd.DataFrame({
        "Nombre": df.isnull().sum(),
        "Pourcentage": df.isnull().mean() * 100
    })

    print(missing.sort_values("Pourcentage", ascending=False))

    # Doublons
    print("\n===== DOUBLONS =====")
    print(f"Nombre de doublons : {df.duplicated().sum()}")

    # Statistiques descriptives de la cible
    target = cfg["data"]["target"]

    print("\n===== STATISTIQUES DU PRIX =====")
    print(df[target].describe())

    # Création du dossier des graphiques
    figures = path("reports/figures")
    figures.mkdir(parents=True, exist_ok=True)

    # Distribution des prix
    plt.figure(figsize=(10, 6))
    plt.hist(
        df[target].dropna(),
        bins=50,
        color="steelblue",
        edgecolor="black"
    )
    plt.title("Distribution des prix par nuit")
    plt.xlabel("Prix par nuit (€)")
    plt.ylabel("Nombre d'annonces")
    plt.tight_layout()
    plt.savefig(figures / "distribution_prix.png")
    plt.close()

    # Valeurs manquantes
    plt.figure(figsize=(10, 8))
    missing["Pourcentage"].sort_values().plot.barh(
        color="salmon"
    )
    plt.title("Pourcentage des valeurs manquantes")
    plt.xlabel("Pourcentage (%)")
    plt.tight_layout()
    plt.savefig(figures / "valeurs_manquantes.png")
    plt.close()

    print("\nAnalyse exploratoire terminée.")
    print("Graphiques enregistrés dans reports/figures/")


if __name__ == "__main__":
    main()