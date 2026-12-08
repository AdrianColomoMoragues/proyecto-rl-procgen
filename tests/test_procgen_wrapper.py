"""Tests del wrapper de Procgen con la API de Gymnasium.  Ejecutar: pytest"""
import os
import sys

import numpy as np
import pytest
import gymnasium as gym
from gymnasium.utils.env_checker import check_env

import envs  # noqa: F401  (registra Procgen-v0)
from envs.procgen_wrapper import ProcgenEnv, MOVE_ACTIONS


@pytest.fixture
def env():
    e = ProcgenEnv(env_name="maze", distribution_mode="easy")
    yield e
    e.close()


def jugar_episodio(env, rng, seed=None):
    """Juega un episodio con acciones al azar y devuelve (retorno, pasos, terminated, truncated)."""
    env.reset(seed=seed)
    retorno = 0.0
    while True:
        _, r, terminated, truncated, info = env.step(int(rng.integers(4)))
        retorno += r
        if terminated or truncated:
            return retorno, info["steps"], terminated, truncated


# ---------------------------------------------------------------- registro y API
def test_registro_gym_make():
    e = gym.make("Procgen-v0", env_name="maze", distribution_mode="easy")
    obs, info = e.reset(seed=0)
    assert obs.shape == (3, 64, 64)
    e.close()


def test_check_env():
    # Comprobador oficial de Gymnasium: espacios, tipos, reset con semilla, determinismo...
    # (el render se prueba aparte: el comprobador abriría también la ventana "human")
    e = gym.make("Procgen-v0", env_name="maze").unwrapped
    check_env(e, skip_render_check=True)
    e.close()


def test_espacios(env):
    assert env.action_space == gym.spaces.Discrete(4)
    assert env.observation_space.shape == (3, 64, 64)
    assert env.observation_space.dtype == np.uint8


def test_acciones_movimiento():
    # ↑ → ↓ ← en los índices de Procgen
    assert MOVE_ACTIONS == (5, 7, 3, 1)
    full = ProcgenEnv(env_name="maze", action_set="full")
    assert full.action_space.n == 15
    full.close()


@pytest.mark.parametrize("kwargs", [
    {"num_levels": -1}, {"start_level": -1}, {"action_set": "otra"}, {"render_mode": "otro"},
])
def test_parametros_invalidos(kwargs):
    with pytest.raises(ValueError):
        ProcgenEnv(env_name="maze", **kwargs)


# ---------------------------------------------------------------- reset
def test_reset_devuelve_obs_e_info(env):
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert info["steps"] == 0
    assert isinstance(info["level_seed"], int)


def test_misma_semilla_mismo_nivel(env):
    obs1, info1 = env.reset(seed=123)
    obs2, info2 = env.reset(seed=123)
    assert info1["level_seed"] == info2["level_seed"]
    assert np.array_equal(obs1, obs2)


def test_distinta_semilla_distinto_nivel(env):
    seeds = {env.reset(seed=s)[1]["level_seed"] for s in range(10)}
    assert len(seeds) == 10  # niveles ilimitados: prácticamente nunca se repiten


def test_reset_a_mitad_de_episodio(env):
    env.reset(seed=0)
    for _ in range(5):
        env.step(0)
    obs, info = env.reset()
    assert info["steps"] == 0


# ---------------------------------------------------------------- niveles
def test_un_solo_nivel():
    e = ProcgenEnv(env_name="maze", num_levels=1, start_level=42)
    rng = np.random.default_rng(0)
    for s in range(5):
        _, info = e.reset(seed=s)
        assert info["level_seed"] == 42
    jugar_episodio(e, rng)
    _, info = e.reset()  # tras terminar: sigue siendo el nivel 42
    assert info["level_seed"] == 42
    e.close()


def test_rango_de_niveles():
    e = ProcgenEnv(env_name="maze", num_levels=5, start_level=100)
    vistos = {e.reset(seed=s)[1]["level_seed"] for s in range(40)}
    assert vistos <= set(range(100, 105))
    assert len(vistos) > 1
    e.close()


# ---------------------------------------------------------------- step
def test_step_antes_de_reset(env):
    with pytest.raises(RuntimeError):
        env.step(0)


@pytest.mark.parametrize("accion", [-1, 4, 15])
def test_accion_invalida(env, accion):
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(accion)


def test_step_devuelve_cinco_valores(env):
    env.reset(seed=0)
    obs, r, terminated, truncated, info = env.step(0)
    assert env.observation_space.contains(obs)
    assert isinstance(r, float)
    assert isinstance(terminated, bool) and isinstance(truncated, bool)
    assert info["steps"] == 1


def test_episodios_aleatorios():
    # Llegar al queso: terminated y recompensa 10. Agotar el tiempo: truncated a los 500 pasos.
    e = ProcgenEnv(env_name="maze")
    rng = np.random.default_rng(0)
    resultados = [jugar_episodio(e, rng, seed=s) for s in range(15)]
    for retorno, pasos, terminated, truncated in resultados:
        assert terminated != truncated
        if terminated:
            assert retorno == 10.0 and pasos <= 500
        else:
            assert retorno == 0.0 and pasos == 500
    assert any(t for _, _, t, _ in resultados)      # alguno llega
    assert any(tr for _, _, _, tr in resultados)    # alguno se queda sin tiempo
    e.close()


def test_step_tras_fin_exige_reset():
    e = ProcgenEnv(env_name="maze")
    jugar_episodio(e, np.random.default_rng(0), seed=0)
    with pytest.raises(RuntimeError):
        e.step(0)
    e.close()


def test_tras_fin_reset_da_nivel_nuevo():
    e = ProcgenEnv(env_name="maze")
    _, info = e.reset(seed=0)
    primero = info["level_seed"]
    rng = np.random.default_rng(0)
    while True:
        *_, terminated, truncated, _ = e.step(int(rng.integers(4)))
        if terminated or truncated:
            break
    _, info = e.reset()
    assert info["level_seed"] != primero and info["steps"] == 0
    e.close()


def test_moverse_cambia_la_imagen(env):
    # Con alguna de las 4 acciones el ratón se mueve (no puede estar rodeado de paredes)
    obs0, _ = env.reset(seed=0)
    cambia = []
    for a in range(4):
        env.reset(seed=0)
        obs, *_ = env.step(a)
        cambia.append(not np.array_equal(obs, obs0))
    assert any(cambia)


# ---------------------------------------------------------------- render
def test_render_rgb_array():
    e = ProcgenEnv(env_name="maze", render_mode="rgb_array")
    obs, _ = e.reset(seed=0)
    frame = e.render()
    assert frame.shape == (512, 512, 3) and frame.dtype == np.uint8
    assert obs.shape == (3, 64, 64)  # la observación del agente no cambia
    e.close()


@pytest.mark.skipif(sys.platform != "win32" and not os.environ.get("DISPLAY"),
                    reason="necesita pantalla para abrir la ventana")
def test_render_human():
    # Abre la ventana, da unos pasos rápidos y la cierra
    e = ProcgenEnv(env_name="maze", render_mode="human", render_fps=1000)
    obs, _ = e.reset(seed=0)
    for a in range(4):
        obs, *_ = e.step(a)
    assert obs.shape == (3, 64, 64) and e.render() is None
    e.reset(seed=1)  # recrea el motor pero reutiliza la misma ventana
    e.step(0)
    e.close()


def test_render_none(env):
    env.reset(seed=0)
    assert env.render() is None
