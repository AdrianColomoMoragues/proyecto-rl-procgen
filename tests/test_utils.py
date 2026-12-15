"""Tests de utils/config.py y utils/results.py.  Ejecutar: pytest"""
import csv
import json

import pytest

from utils.config import load_config
from utils.results import (PROJECT_ROOT, CSVLogger, last_run, make_run_dir, save_config,
                           save_json)

YAML_OK = """
experiment: prueba
agent: {type: random}
env: {env_name: maze}
seeds: [0, 1]
eval: {episodes: 3}
"""


# ---------------------------------------------------------------- config
def test_load_config_ok(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(YAML_OK, encoding="utf-8")
    config = load_config(p)
    assert config["experiment"] == "prueba"
    assert config["seeds"] == [0, 1]
    assert config["env"]["env_name"] == "maze"


def test_load_config_archivo_real():
    config = load_config(PROJECT_ROOT / "configs" / "random.yaml")
    assert config["env"]["env_name"] == "maze"
    assert len(config["seeds"]) == 5


def test_load_config_no_existe(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "no_existe.yaml")


def test_load_config_falta_clave(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("experiment: x\nagent: {}\nenv: {}\nseeds: [0]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="eval"):
        load_config(p)


@pytest.mark.parametrize("seeds", ["0", "[]"])
def test_load_config_semillas_invalidas(tmp_path, seeds):
    p = tmp_path / "c.yaml"
    p.write_text(YAML_OK.replace("[0, 1]", seeds), encoding="utf-8")
    with pytest.raises(ValueError, match="seeds"):
        load_config(p)


# ---------------------------------------------------------------- results
def test_make_run_dir_no_reutiliza(tmp_path):
    a = make_run_dir("exp", root=tmp_path)
    b = make_run_dir("exp", root=tmp_path)  # mismo segundo -> sufijo _2
    assert a.exists() and b.exists() and a != b
    assert a.parent == tmp_path / "exp"


def test_save_config(tmp_path):
    run_dir = make_run_dir("exp", root=tmp_path)
    path = save_config(run_dir, {"experiment": "exp", "seeds": [0]})
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["config"]["seeds"] == [0]
    for clave in ("fecha", "git_commit", "python", "sistema", "dispositivo", "versiones", "comando"):
        assert clave in data["meta"]
    assert data["meta"]["versiones"]["procgen"] is not None


def test_save_json_con_tildes(tmp_path):
    save_json(tmp_path / "s.json", {"éxito": 0.5})
    assert json.loads((tmp_path / "s.json").read_text(encoding="utf-8")) == {"éxito": 0.5}


def test_csv_logger(tmp_path):
    path = tmp_path / "episodes.csv"
    with CSVLogger(path) as log:
        log.write({"seed": 0, "episode": 0, "return": 10.0})
        log.write({"seed": 0, "episode": 1, "return": 0.0})
    with open(path, newline="", encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    assert len(filas) == 2
    assert filas[0] == {"seed": "0", "episode": "0", "return": "10.0"}


def test_last_run_devuelve_la_ejecucion_mas_reciente_con_modelo(tmp_path):
    for nombre, con_modelo in [("20261201-100000", True), ("20261202-100000", True),
                               ("20261203-100000", False)]:   # la última no tiene modelo
        d = tmp_path / "exp" / nombre
        d.mkdir(parents=True)
        if con_modelo:
            (d / "models").mkdir()
            (d / "models" / "ppo_seed0.pt").write_bytes(b"")
    assert last_run("exp", root=tmp_path).name == "20261202-100000"
    with pytest.raises(FileNotFoundError):
        last_run("no_existe", root=tmp_path)
