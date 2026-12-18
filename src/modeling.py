from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)


def make_pipeline(name, cfg):

    # Récupération des hyperparamètres
    params = cfg["training"]["models"][name]
    seed = cfg["split"]["seed"]

    # Prétraitement des variables numériques
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Prétraitement des variables catégorielles
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="constant",
            fill_value="inconnu"
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore"
        ))
    ])

    # Combinaison des transformations
    preprocessor = ColumnTransformer([
        (
            "numeric",
            numeric_pipeline,
            cfg["data"]["numeric"]
        ),
        (
            "categorical",
            categorical_pipeline,
            cfg["data"]["categorical"]
        )
    ])

    # Définition des modèles
    models = {
        "baseline": lambda: DummyRegressor(
            strategy="median",
            **params
        ),

        "ridge": lambda: Ridge(**params),

        "random_forest": lambda: RandomForestRegressor(
            random_state=seed,
            **params
        ),

        "gradient_boosting": lambda: GradientBoostingRegressor(
            random_state=seed,
            **params
        )
    }

    # Sélection du modèle
    if name not in models:
        raise ValueError(f"Modèle inconnu : {name}")

    model = models[name]()

    # Construction du pipeline complet
    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("regressor", model)
    ])

    return pipeline