"""Tests de otros_juegos (fuera del código principal).  Ejecutar: pytest otros_juegos -v"""
from pathlib import Path

import numpy as np
import pytest
from procgen.env import ENV_NAMES

from agents.ppo_agent import PPOAgent
from envs.procgen_vec_env import ProcgenVecEnv
from envs.procgen_wrapper import ProcgenEnv
from utils.config import load_config

CONFIGS = sorted((Path(__file__).parents[1] / 'configs').glob('*.yaml'))


@pytest.mark.parametrize('path', CONFIGS, ids=[p.stem for p in CONFIGS])
def test_configs(path):
    c = load_config(path)
    assert c['env']['env_name'] == path.stem and c['env']['env_name'] in ENV_NAMES
    assert c['env']['action_set'] == 'full'
    assert c['experiment'] == f'otros_juegos/{path.stem}'


@pytest.mark.parametrize('juego', ENV_NAMES)
def test_todos_los_juegos_funcionan_con_el_wrapper(juego):
    # Los 16 juegos de Procgen con las 15 acciones: imagen (3,64,64) y un episodio corto sin errores
    env = ProcgenEnv(env_name=juego, action_set='full')
    obs, info = env.reset(seed=0)
    assert obs.shape == (3, 64, 64) and env.action_space.n == 15
    for a in range(30):
        obs, r, term, trunc, info = env.step(a % 15)
        if term or trunc:
            break
    env.close()


def test_ppo_entrena_en_coinrun():
    env = ProcgenVecEnv(num_envs=4, env_name='coinrun', action_set='full', num_levels=10)
    agent = PPOAgent(env, {'seed': 0, 'network': 'nature', 'n_steps': 16, 'n_minibatches': 2})
    assert agent.action_size == 15
    agent.train(total_steps=4 * 16 * 2)
    env.close()
    assert len(agent.updates) == 2 and np.isfinite(agent.updates[-1]['entropy'])
