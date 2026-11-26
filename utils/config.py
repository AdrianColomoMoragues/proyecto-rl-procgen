"""Lectura de la configuración de un experimento (archivo YAML)."""
from pathlib import Path

import yaml

# Claves que todo experimento debe tener
REQUIRED_KEYS = ("experiment", "agent", "env", "seeds", "eval")


def load_config(path):
    """Lee un YAML y comprueba que tiene las claves obligatorias.

    Devuelve un diccionario. Lanza FileNotFoundError si no existe el archivo
    y ValueError si falta alguna clave o las semillas no son una lista.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No existe el archivo de configuración: {path}")

    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)  # safe_load: solo tipos básicos, no ejecuta código

    if not isinstance(config, dict):
        raise ValueError(f"{path} no contiene un diccionario YAML")
    missing = [k for k in REQUIRED_KEYS if k not in config]
    if missing:
        raise ValueError(f"Faltan claves en {path.name}: {missing}")
    if not isinstance(config["seeds"], list) or not config["seeds"]:
        raise ValueError("'seeds' debe ser una lista no vacía, p. ej. [0, 1, 2, 3, 4]")
    return config