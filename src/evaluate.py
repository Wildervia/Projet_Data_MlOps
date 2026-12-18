from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score
)


def regression_metrics(y_true, y_pred):
    """Calcule les métriques de régression."""

    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred))
    }


def save_diagnostics(y_true, y_pred, folder, prefix):
    """Enregistre les prédictions et les graphiques."""

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    residuals = y_true - y_pred

    # Enregistrement des prédictions
    results = pd.DataFrame({
        "prix_reel": y_true,
        "prix_predit": y_pred,
        "residu": residuals
    })

    results.to_csv(
        folder / f"{prefix}_predictions.csv",
        index=False
    )

    # Création des graphiques
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Prix réels contre prix prédits
    axes[0].scatter(y_true, y_pred, alpha=0.5)

    minimum = min(y_true.min(), y_pred.min())
    maximum = max(y_true.max(), y_pred.max())

    axes[0].plot(
        [minimum, maximum],
        [minimum, maximum],
        "r--"
    )

    axes[0].set_title("Prix réels vs Prix prédits")
    axes[0].set_xlabel("Prix réel (€)")
    axes[0].set_ylabel("Prix prédit (€)")

    # Analyse des résidus
    axes[1].scatter(y_pred, residuals, alpha=0.5)
    axes[1].axhline(y=0, color="red", linestyle="--")
    axes[1].set_title("Analyse des résidus")
    axes[1].set_xlabel("Prix prédit (€)")
    axes[1].set_ylabel("Résidu (€)")

    fig.tight_layout()

    fig.savefig(
        folder / f"{prefix}_diagnostics.png",
        dpi=150
    )

    plt.close(fig)