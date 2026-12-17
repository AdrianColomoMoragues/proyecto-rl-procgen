"""Tests de la memoria y del agente DQN (Double DQN y multi-step).  Ejecutar: pytest"""
import gymnasium as gym
import numpy as np
import pytest
import torch

from agents.dqn_agent import DQNAgent
from agents.networks import ImpalaQNetwork, QNetwork
from agents.replay_buffer import ReplayBuffer


class LineaEnv(gym.Env):
    """Entorno de juguete: cada paso da recompensa 1; el episodio acaba en el paso 5.

    La imagen es una constante con el número de paso, para poder reconocer cada estado.
    """
    observation_space = gym.spaces.Box(0, 255, (3, 64, 64), np.uint8)
    action_space = gym.spaces.Discrete(4)
    render_mode = None

    def __init__(self, length=5, truncate=False):
        self.length, self.truncate = length, truncate

    def _obs(self):
        return np.full((3, 64, 64), self.t, np.uint8)

    def reset(self, seed=None, options=None):
        self.t = 0
        return self._obs(), {'steps': 0, 'level_seed': 0}

    def step(self, action):
        self.t += 1
        end = self.t >= self.length
        terminated, truncated = (False, end) if self.truncate else (end, False)
        return self._obs(), 1.0, terminated, truncated, {'steps': self.t, 'level_seed': 0}


# ---------------------------------------------------------------- memoria
def test_buffer_guarda_n_steps():
    b = ReplayBuffer(capacity=10, seed=0)
    s = np.zeros((3, 64, 64), np.uint8)
    b.push(s, 1, 2.5, s, True, 3)
    b.push(s, 2, 1.0, s, False)            # por defecto n = 1
    states, actions, rewards, next_states, terminateds, n_steps = b.sample(2)
    assert states.shape == (2, 3, 64, 64) and states.dtype == np.uint8
    assert actions.dtype == np.int64
    assert sorted(n_steps.tolist()) == [1.0, 3.0]


def test_buffer_capacidad():
    b = ReplayBuffer(capacity=3, seed=0)
    s = np.zeros((3, 64, 64), np.uint8)
    for i in range(5):
        b.push(s, i, 0.0, s, False)
    assert len(b) == 3 and [t[1] for t in b.buffer] == [2, 3, 4]


# ---------------------------------------------------------------- redes
@pytest.mark.parametrize('network, cls, n_params', [('nature', QNetwork, 602788),
                                                     ('impala', ImpalaQNetwork, 623172)])
def test_redes(network, cls, n_params):
    agent = DQNAgent(LineaEnv(), {'network': network, 'seed': 0})
    assert isinstance(agent.q_net, cls)
    assert sum(p.numel() for p in agent.q_net.parameters()) == n_params
    q = agent.q_net(torch.zeros((2, 3, 64, 64), dtype=torch.uint8, device=agent.device))
    assert q.shape == (2, 4)


# ---------------------------------------------------------------- multi-step
def transiciones(n_step, truncate=False, gamma=0.5):
    agent = DQNAgent(LineaEnv(truncate=truncate),
                     {'n_step': n_step, 'gamma': gamma, 'seed': 0, 'learning_starts': 10**9})
    agent.train(total_steps=5)              # un episodio exacto; no entrena (learning_starts)
    # (paso del estado inicial, recompensa, paso del estado siguiente, terminated, n)
    return [(int(s[0, 0, 0]), r, int(ns[0, 0, 0]), t, n) for s, a, r, ns, t, n in agent.buffer.buffer]


def test_un_paso_igual_que_dqn():
    assert transiciones(1) == [(0, 1.0, 1, False, 1), (1, 1.0, 2, False, 1), (2, 1.0, 3, False, 1),
                               (3, 1.0, 4, False, 1), (4, 1.0, 5, True, 1)]


def test_tres_pasos():
    # r = 1 + 0,5 + 0,25 = 1,75 y s' tres pasos después; al final, ventanas más cortas
    assert transiciones(3) == [(0, 1.75, 3, False, 3), (1, 1.75, 4, False, 3), (2, 1.75, 5, True, 3),
                               (3, 1.5, 5, True, 2), (4, 1.0, 5, True, 1)]


def test_tres_pasos_truncado():
    # si se acaba el tiempo, el último estado no es terminal: se hará bootstrap
    assert all(not t for _, _, _, t, _ in transiciones(3, truncate=True))


def test_una_transicion_por_paso():
    for n in (1, 3, 5, 10):
        assert len(transiciones(n)) == 5


# ---------------------------------------------------------------- update
@pytest.mark.parametrize('double_dqn', [False, True])
@pytest.mark.parametrize('n_step', [1, 3])
def test_update_devuelve_perdida(double_dqn, n_step):
    agent = DQNAgent(LineaEnv(length=20), {'double_dqn': double_dqn, 'n_step': n_step, 'seed': 0,
                                           'learning_starts': 8, 'batch_size': 8})
    results = agent.train(total_steps=40)
    assert len(results) == 2
    assert all(np.isfinite(r['loss']) for r in results)
