"""Guardado de resultados: una carpeta por ejecución en results/<experimento>/<fecha-hora>/.

Cada ejecución guarda:
  config.json  -> la configuración usada + metadatos (fecha, versiones, GPU, comando)
  *.csv        -> resultados en crudo, una fila por episodio (CSVLogger)
  summary.json -> resumen final (save_json)
"""
import csv
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]  # utils/ -> raíz del proyecto
RESULTS_ROOT = PROJECT_ROOT / "results"


def make_run_dir(experiment, root=None):
    """Crea results/<experiment>/<YYYYmmdd-HHMMSS>/ sin reutilizar carpetas."""
    root = Path(root) if root is not None else RESULTS_ROOT
    base = root / experiment / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir, i = base, 2
    while run_dir.exists():               # dos ejecuciones en el mismo segundo
        run_dir = base.with_name(f"{base.name}_{i}")
        i += 1
    run_dir.mkdir(parents=True)
    return run_dir


def last_run(experiment, pattern="models/*.pt", root=None):
    """Carpeta más reciente de results/<experiment>/ que contenga `pattern`.

    Las carpetas se llaman <YYYYmmdd-HHMMSS>, así que la última en orden alfabético
    es la más reciente. Lanza FileNotFoundError si no hay ninguna.
    """
    base = (Path(root) if root is not None else RESULTS_ROOT) / experiment
    runs = sorted(d for d in base.glob("*") if d.is_dir() and any(d.glob(pattern)))
    if not runs:
        raise FileNotFoundError(f"No hay ejecuciones con {pattern} en {base}")
    return runs[-1]


def _git_commit():
    """Commit actual (abreviado) o None si no hay repositorio git."""
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _versions():
    """Versiones de las librerías principales (None si no está instalada)."""
    versions = {}
    for name in ("gymnasium", "numpy", "torch", "procgen", "yaml"):
        try:
            module = __import__(name)
            version = getattr(module, "__version__", None)
            versions[name] = str(version).strip() if version else None  # procgen trae un "\n"
        except Exception:
            versions[name] = None
    return versions


def _device():
    """GPU que verá PyTorch (o 'cpu')."""
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    return "cpu"


def save_json(path, data):
    """Escribe un diccionario en JSON legible (UTF-8, con sangría)."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)


def save_config(run_dir, config):
    """Guarda config.json = {'config': ..., 'meta': ...} y devuelve su ruta."""
    meta = {
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "python": sys.version.split()[0],
        "sistema": platform.platform(),
        "dispositivo": _device(),
        "versiones": _versions(),
        "comando": " ".join(sys.argv),
    }
    path = Path(run_dir) / "config.json"
    save_json(path, {"config": config, "meta": meta})
    return path


class CSVLogger:
    """Escribe filas (diccionarios) en un CSV; la cabecera sale de la primera fila.

    Se usa como context manager:
        with CSVLogger(run_dir / "episodes.csv") as log:
            log.write({"seed": 0, "episode": 0, "return": 10.0})
    """

    def __init__(self, path):
        self.path = Path(path)
        self._file = open(self.path, "w", newline="", encoding="utf-8")
        self._writer = None

    def write(self, row):
        if self._writer is None:
            self._writer = csv.DictWriter(self._file, fieldnames=list(row.keys()))
            self._writer.writeheader()
        self._writer.writerow(row)
        self._file.flush()  # si el entrenamiento se corta, lo escrito no se pierde

    def close(self):
        if not self._file.closed:
            self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()