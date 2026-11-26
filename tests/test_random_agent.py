"""Tests del agente aleatorio y de utils/evaluation.py.  Ejecutar: pytest"""
import math

import pytest

from agents.random_agent import RandomAgent
from envs.procgen_wrapper import ProcgenEnv
from utils.evaluation import mean_std, summarize, summarize_seeds


@pytest.fixture
def env():
    e = ProcgenEnv(env_name='maze')
    yield e
    e.close()


# ---------------------------------------------------------------- agente
def test_acciones_validas(env):
    agent = RandomAgent(env, {'seed': 0})
    acciones = [agent.act(None) for _ in range(200)]
    assert all(isinstance(a, int) and env.action_space.contains(a) for a in acciones)
    assert set(acciones) == {0, 1, 2, 3}  # usa los 4 movimientos


def test_misma_semilla_mismas_acciones(env):
    a = RandomAgent(env, {'seed': 3})
    b = RandomAgent(env, {'seed': 3})
    assert [a.act(None) for _ in range(50)] == [b.act(None) for _ in range(50)]


def test_no_toca_el_espacio_del_entorno(env):
    agent = RandomAgent(env, {'seed': 0})
    assert agent.action_space is not env.action_space


def test_params_por_defecto(env):
    agent = RandomAgent(env)
    assert agent.seed is None and agent.action_size == 4 and agent.results == []


# ---------------------------------------------------------------- test()
def test_test_devuelve_un_resultado_por_episodio(env):
    results = RandomAgent(env, {'seed': 0}).test(total_episodes=3)
    assert len(results) == 3
    for i, r in enumerate(results):
        assert set(r) == {'episode', 'level_seed', 'reward', 'steps', 'success'}
        assert r['episode'] == i
        assert r['success'] in (0, 1)
        assert r['reward'] == 10.0 * r['success']   # el +10 del queso se cuenta
        assert 1 <= r['steps'] <= 500


def test_test_reproducible():
    def jugar():
        e = ProcgenEnv(env_name='maze', num_levels=200, start_level=0)
        results = RandomAgent(e, {'seed': 1}).test(total_episodes=5)
        e.close()
        return results
    a, b = jugar(), jugar()
    assert a == b
    assert all(0 <= r['level_seed'] < 200 for r in a)


def test_un_nivel_imposible_para_el_aleatorio():
    # Referencia: en el nivel 7 el aleatorio no llega en 500 pasos
    e = ProcgenEnv(env_name='maze', num_levels=1, start_level=7)
    results = RandomAgent(e, {'seed': 0}).test(total_episodes=2)
    e.close()
    assert all(r['level_seed'] == 7 and r['success'] == 0 and r['steps'] == 500 for r in results)


def test_save_results(env):
    agent = RandomAgent(env, {'seed': 0})
    agent.test(total_episodes=2)
    assert agent.results == []                 # por defecto no guarda
    agent.test(total_episodes=2, save_results=True)
    assert len(agent.results) == 2


# ---------------------------------------------------------------- evaluation.py
RESULTADOS = [{'reward': 10.0, 'steps': 20, 'success': 1},
              {'reward': 0.0, 'steps': 500, 'success': 0},
              {'reward': 10.0, 'steps': 40, 'success': 1}]


def test_summarize():
    s = summarize(RESULTADOS)
    assert s['success_rate'] == pytest.approx(2 / 3)
    assert s['mean_reward'] == pytest.approx(20 / 3)
    assert s['mean_steps'] == pytest.approx(560 / 3)
    assert s['mean_steps_success'] == pytest.approx(30)


def test_summarize_sin_exitos():
    s = summarize([{'reward': 0.0, 'steps': 500, 'success': 0}])
    assert s['success_rate'] == 0 and math.isnan(s['mean_steps_success'])


def test_mean_std():
    assert mean_std([1.0, 3.0]) == {'mean': 2.0, 'std': 1.0}
    assert mean_std([1.0, float('nan')]) == {'mean': 1.0, 'std': 0.0}
    assert mean_std([float('nan')]) == {'mean': None, 'std': None}


def test_summarize_seeds():
    s = summarize_seeds([summarize(RESULTADOS),
                         summarize([{'reward': 0.0, 'steps': 500, 'success': 0}])])
    assert s['success_rate']['mean'] == pytest.approx(1 / 3)
    assert s['mean_steps_success'] == {'mean': 30.0, 'std': 0.0}   # el NaN se ignora