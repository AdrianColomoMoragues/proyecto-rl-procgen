"""Tests de ProcgenVecEnv (varios laberintos a la vez).  Ejecutar: pytest tests/test_procgen_vec_env.py -v"""
import numpy as np
import pytest

from envs.procgen_vec_env import ProcgenVecEnv

N = 8


@pytest.fixture
def venv():
    e = ProcgenVecEnv(num_envs=N, env_name="maze", num_levels=10, start_level=0)
    yield e
    e.close()


def jugar(venv, pasos, seed=0):
    """Juega con acciones al azar y devuelve una lista de episodios terminados:
    (nivel, pasos, recompensa, terminated, truncated)."""
    rng = np.random.default_rng(seed)
    venv.reset(seed=seed)
    retornos = np.zeros(venv.num_envs)
    episodios = []
    for _ in range(pasos):
        _, r, term, trunc, info = venv.step(rng.integers(4, size=venv.num_envs))
        retornos += r
        for i in np.flatnonzero(term | trunc):
            episodios.append((info["level_seed"][i], info["steps"][i], retornos[i],
                              term[i], trunc[i]))
            retornos[i] = 0.0
    return episodios


def test_formas_y_tipos(venv):
    obs, info = venv.reset(seed=0)
    assert obs.shape == (N, 3, 64, 64) and obs.dtype == np.uint8
    assert info["level_seed"].shape == (N,)
    obs, r, term, trunc, info = venv.step(np.zeros(N, dtype=int))
    assert obs.shape == (N, 3, 64, 64)
    assert r.shape == term.shape == trunc.shape == (N,)
    assert r.dtype == np.float32 and term.dtype == bool and trunc.dtype == bool
    assert venv.action_space.n == 4


def test_acciones_incorrectas(venv):
    venv.reset(seed=0)
    with pytest.raises(ValueError):
        venv.step(np.zeros(N - 1, dtype=int))   # faltan acciones
    with pytest.raises(ValueError):
        venv.step(np.full(N, 4))                 # solo hay 0..3


def test_step_sin_reset():
    e = ProcgenVecEnv(num_envs=2)
    with pytest.raises(RuntimeError):
        e.step(np.zeros(2, dtype=int))
    e.close()


def test_niveles_dentro_del_rango(venv):
    _, info = venv.reset(seed=0)
    assert np.all((info["level_seed"] >= 0) & (info["level_seed"] < 10))
    for nivel, *_ in jugar(venv, 1500):
        assert 0 <= nivel < 10


def test_misma_semilla_mismos_niveles(venv):
    obs1, info1 = venv.reset(seed=3)
    obs2, info2 = venv.reset(seed=3)
    assert np.array_equal(info1["level_seed"], info2["level_seed"])
    assert np.array_equal(obs1, obs2)


def test_fin_de_episodio(venv):
    # Cada episodio acaba en queso (terminated, recompensa 10) o a los 500 pasos (truncated)
    episodios = jugar(venv, 1500)
    assert len(episodios) > 0
    for nivel, pasos, retorno, term, trunc in episodios:
        assert term != trunc
        if term:
            assert retorno == 10.0 and pasos <= 500
        else:
            assert retorno == 0.0 and pasos == 500


def test_reinicio_automatico(venv):
    # Tras terminar, el contador de pasos de ese entorno vuelve a empezar sin llamar a reset()
    rng = np.random.default_rng(0)
    venv.reset(seed=0)
    for _ in range(600):
        _, _, term, trunc, _ = venv.step(rng.integers(4, size=N))
        if (term | trunc).any():
            break
    hecho = np.flatnonzero(term | trunc)
    _, _, _, _, info = venv.step(rng.integers(4, size=N))
    assert np.all(info["steps"][hecho] == 1)


def test_penalizacion_por_paso():
    # Con step_penalty = 0,01: cada paso resta 0,01; queso en k pasos -> 10 − 0,01·k; 500 pasos -> −5
    e = ProcgenVecEnv(num_envs=N, num_levels=10, step_penalty=0.01)
    episodios = jugar(e, 1500)
    e.close()
    assert len(episodios) > 0
    for nivel, pasos, retorno, term, trunc in episodios:
        if term:
            assert retorno == pytest.approx(10.0 - 0.01 * pasos, abs=1e-3)
        else:
            assert retorno == pytest.approx(-5.0, abs=1e-3) and pasos == 500


def test_penalizacion_negativa():
    with pytest.raises(ValueError):
        ProcgenVecEnv(num_envs=2, step_penalty=-0.01)
