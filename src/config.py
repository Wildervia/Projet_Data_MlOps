from pathlib import Path
import json
import yaml


# Chemin de la racine du projet
ROOT = Path(__file__).resolve().parents[1]


def path(relative):
    """Retourne le chemin absolu d'un fichier du projet."""
    return ROOT / relative


def load_config():
    """Charge les paramètres depuis params.yaml."""
    with path("params.yaml").open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def features(cfg):
    """Retourne la liste des variables explicatives."""
    return cfg["data"]["numeric"] + cfg["data"]["categorical"]


def write_json(relative, data):
    """Enregistre les résultats dans un fichier JSON."""
    destination = path(relative)

    destination.parent.mkdir(parents=True, exist_ok=True)

    with destination.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)