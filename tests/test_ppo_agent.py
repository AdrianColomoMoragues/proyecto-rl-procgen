"""Tests del agente PPO.  Ejecutar: pytest tests/test_ppo_agent.py -v"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from gymnasium import spaces

from agents.ppo_agent import PPOAgent, clipped_policy_loss
from agents.ppo_agent import generalized_advantage_estimation as gae

# Rollout de 3 pasos en 1 entorno, con γ = 0,5 para hacer las cuentas a mano:
# recompensas 0, 0, 10 (queso al final); V(s_0..s_2) = 1, 2, 3; V del estado de corte = 4
R = [[0.0], [0.0], [10.0]]
V = [[1.0], [2.0], [3.0]]
SIN_FIN = [[0], [0], [0]]
LAST = [4.0]
GAMMA = 0.5


def test_lambda_0_es_el_error_td():
    # λ = 0: A_t = δ_t = r + γ·V(s') − V(s)
    #   δ_2 = 10 + 0,5·4 − 3 = 9;  δ_1 = 0 + 0,5·3 − 2 = −0,5;  δ_0 = 0 + 0,5·2 − 1 = 0
    A = gae(R, V, SIN_FIN, GAMMA, 0.0, LAST)
    assert A[:, 0] == pytest.approx([0.0, -0.5, 9.0])


def test_lambda_1_es_retorno_menos_valor():
    # λ = 1: A_t = G_t − V(s_t), con G cortado en V del estado final:
    #   G_2 = 10 + 0,5·4 = 12;  G_1 = 0,5·12 = 6;  G_0 = 0,5·6 = 3  →  A = 2, 4, 9
    A = gae(R, V, SIN_FIN, GAMMA, 1.0, LAST)
    assert A[:, 0] == pytest.approx([2.0, 4.0, 9.0])


def test_fin_de_episodio_corta_la_suma():
    # El episodio termina en t = 1 y en t = 2 empieza otro nivel (reinicio automático).
    # En t = 1 no se suma γ·V(s_2) ni la ventaja del nivel nuevo:
    #   A_2 = 9 (igual);  A_1 = 0 − 2 = −2;  A_0 = δ_0 + γλ·A_1 = 0 + 0,5·(−2) = −1
    A = gae(R, V, [[0], [1], [0]], GAMMA, 1.0, LAST)
    assert A[:, 0] == pytest.approx([-1.0, -2.0, 9.0])


def test_entornos_independientes():
    # Dos entornos a la vez dan lo mismo que cada uno por separado
    R2 = [[0.0, 1.0], [0.0, 0.0], [10.0, 0.0]]
    V2 = [[1.0, 0.5], [2.0, 0.5], [3.0, 0.5]]
    D2 = [[0, 1], [0, 0], [0, 0]]
    L2 = [4.0, 2.0]
    juntos = gae(R2, V2, D2, 0.9, 0.95, L2)
    for i in range(2):
        solo = gae(np.array(R2)[:, [i]], np.array(V2)[:, [i]], np.array(D2)[:, [i]],
                   0.9, 0.95, [L2[i]])
        assert juntos[:, i] == pytest.approx(solo[:, 0])


def test_forma_y_objetivos_del_critico():
    T, N = 5, 4
    rng = np.random.default_rng(0)
    values = rng.normal(size=(T, N)).astype(np.float32)
    A = gae(np.zeros((T, N)), values, np.zeros((T, N)), 0.99, 0.95, np.zeros(N))
    assert A.shape == (T, N) and A.dtype == np.float32
    # λ = 1 y sin recompensas: y_t = A_t + V(s_t) es el retorno, que es 0
    A1 = gae(np.zeros((T, N)), values, np.zeros((T, N)), 0.99, 1.0, np.zeros(N))
    assert A1 + values == pytest.approx(np.zeros((T, N)), abs=1e-6)


# ------------------------------------------------------------------ recorte de PPO
# Los cuatro casos de la diapositiva "El mínimo, caso por caso" (ε = 0,2, A = ±1):
#   (cociente ρ, ventaja A, objetivo esperado, ¿tiene gradiente?)
CASOS = [
    (1.5, +1.0, 1.2, False),   # la acción buena ya subió mucho  -> recortado, frena
    (0.6, +1.0, 0.6, True),    # la acción buena bajó            -> sin recortar, corrige
    (0.6, -1.0, -0.8, False),  # la acción mala ya bajó mucho    -> recortado, frena
    (1.5, -1.0, -1.5, True),   # la acción mala subió            -> sin recortar, corrige
]


@pytest.mark.parametrize("rho, A, objetivo, con_gradiente", CASOS)
def test_recorte_caso_por_caso(rho, A, objetivo, con_gradiente):
    old = torch.tensor([0.0])
    log_p = torch.tensor([np.log(rho)], dtype=torch.float32, requires_grad=True)
    loss = clipped_policy_loss(log_p, old, torch.tensor([A]), clip_epsilon=0.2)
    assert loss.item() == pytest.approx(-objetivo, abs=1e-6)   # pérdida = − objetivo
    loss.backward()
    assert (abs(log_p.grad.item()) > 1e-6) == con_gradiente


# ------------------------------------------------------------------ agente
N = 2


@pytest.fixture
def agente():
    env = SimpleNamespace(action_space=spaces.Discrete(4), num_envs=N)
    return PPOAgent(env, {'seed': 0, 'n_steps': 8, 'n_minibatches': 2})


def imagenes(n, seed=0):
    return np.random.default_rng(seed).integers(0, 256, size=(n, 3, 64, 64), dtype=np.uint8)


def test_tamanos_del_lote(agente):
    assert agente.batch_size == 8 * N
    assert agente.minibatch_size == 8


def test_act(agente):
    a = agente.act(imagenes(1)[0])
    assert isinstance(a, int) and 0 <= a < 4
    assert 0 <= agente.act(imagenes(1)[0], deterministic=True) < 4


def test_act_batch(agente):
    actions, log_probs, values = agente.act_batch(imagenes(N))
    assert actions.shape == log_probs.shape == values.shape == (N,)
    assert np.all((actions >= 0) & (actions < 4))
    assert np.all(log_probs <= 0)                       # log de una probabilidad


def test_misma_semilla_mismos_pesos():
    env = SimpleNamespace(action_space=spaces.Discrete(4), num_envs=N)
    a1, a2 = PPOAgent(env, {'seed': 1}), PPOAgent(env, {'seed': 1})
    for p1, p2 in zip(a1.policy_net.parameters(), a2.policy_net.parameters()):
        assert torch.equal(p1, p2)


def test_update_actor_sube_la_accion_con_ventaja(agente):
    # Ventaja positiva para la acción 2 y negativa para la 0: la 2 debe hacerse más probable
    agente.normalize_advantages = False
    states = torch.as_tensor(imagenes(2), device=agente.device)
    actions = torch.tensor([2, 0], device=agente.device)
    with torch.no_grad():
        _, old = agente.policy_net(states, actions)
    advantages = torch.tensor([1.0, -1.0], device=agente.device)
    for _ in range(5):
        agente.update_actor(states, actions, old, advantages)
    with torch.no_grad():
        _, new = agente.policy_net(states, actions)
    assert new[0] > old[0] and new[1] < old[1]


def test_update_critic_se_acerca_al_objetivo(agente):
    states = torch.as_tensor(imagenes(4), device=agente.device)
    targets = torch.tensor([10.0, 0.0, 5.0, 1.0], device=agente.device)
    primera = agente.update_critic(states, targets)
    for _ in range(30):
        ultima = agente.update_critic(states, targets)
    assert ultima < primera


# ------------------------------------------------------------------ update y train
class BanditVecEnv:
    """Entorno de juguete con N copias: la imagen es siempre negra, cada episodio dura
    1 paso, y solo la acción 2 da recompensa 10 ("el queso"). Un PPO que funciona
    tiene que aprender a elegir la acción 2."""

    def __init__(self, num_envs=8):
        self.num_envs = num_envs
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(0, 255, (3, 64, 64), dtype=np.uint8)
        self.obs = np.zeros((num_envs, 3, 64, 64), dtype=np.uint8)

    def reset(self, seed=None):
        return self.obs.copy(), {'level_seed': np.zeros(self.num_envs, dtype=int),
                                 'steps': np.zeros(self.num_envs, dtype=int)}

    def step(self, actions):
        acierto = np.asarray(actions) == 2
        rewards = np.where(acierto, 10.0, 0.0).astype(np.float32)
        info = {'level_seed': np.zeros(self.num_envs, dtype=int),
                'steps': np.ones(self.num_envs, dtype=int)}
        return self.obs.copy(), rewards, acierto, ~acierto, info


def test_update_devuelve_estadisticas(agente):
    T = agente.n_steps
    rng = np.random.default_rng(0)
    batch = {'states': rng.integers(0, 256, (T, N, 3, 64, 64), dtype=np.uint8),
             'actions': rng.integers(0, 4, (T, N)),
             'log_probs': np.full((T, N), np.log(0.25), dtype=np.float32),
             'values': np.zeros((T, N), dtype=np.float32),
             'rewards': np.zeros((T, N), dtype=np.float32),
             'dones': np.zeros((T, N), dtype=np.float32),
             'last_value': np.zeros(N, dtype=np.float32)}
    stats = agente.update(batch)
    assert set(stats) == {'policy_loss', 'value_loss', 'entropy'}
    assert all(np.isfinite(v) for v in stats.values())
    assert stats['entropy'] <= np.log(4) + 1e-4        # máxima entropía con 4 acciones


def test_train_aprende_el_bandido():
    env = BanditVecEnv(num_envs=8)
    agente = PPOAgent(env, {'seed': 0, 'network': 'nature', 'n_steps': 8,
                            'n_minibatches': 2, 'n_epochs': 3, 'learning_rate': 1e-3})
    results = agente.train(total_steps=8 * 8 * 15)           # 15 actualizaciones
    assert len(agente.updates) == 15
    assert len(results) == 8 * 8 * 15                        # cada paso es un episodio
    primeras = np.mean([r['success'] for r in results[:64]])
    ultimas = np.mean([r['success'] for r in results[-64:]])
    assert primeras < 0.5 < ultimas                          # empieza al azar (~25 %) y aprende
    with torch.no_grad():
        probs = agente.policy_net.distribution(
            torch.zeros((1, 3, 64, 64), dtype=torch.uint8, device=agente.device)).probs
    assert probs[0, 2] > 0.5


def test_train_con_procgen():
    from envs.procgen_vec_env import ProcgenVecEnv
    env = ProcgenVecEnv(num_envs=4, num_levels=1, start_level=5)
    agente = PPOAgent(env, {'seed': 0, 'network': 'nature', 'n_steps': 16, 'n_minibatches': 2})
    agente.train(total_steps=4 * 16 * 2)
    env.close()
    assert len(agente.updates) == 2
    assert agente.updates[-1]['step'] == 128
    for r in agente.results:
        assert r['level_seed'] == 5 and r['success'] in (0, 1)


def test_guardar_y_leer_modelo(agente, tmp_path):
    ruta = tmp_path / 'ppo.pt'
    agente.save_model(ruta)
    env = SimpleNamespace(action_space=spaces.Discrete(4), num_envs=N)
    otro = PPOAgent(env, {'seed': 99})
    otro.read_model(ruta)
    for p1, p2 in zip(agente.value_net.parameters(), otro.value_net.parameters()):
        assert torch.equal(p1, p2)
    for p1, p2 in zip(agente.policy_net.parameters(), otro.policy_net.parameters()):
        assert torch.equal(p1, p2)


def test_test_en_procgen():
    from envs.procgen_wrapper import ProcgenEnv
    env = ProcgenEnv(num_levels=1, start_level=5)
    agente = PPOAgent(env, {'seed': 0, 'network': 'nature'})
    res = agente.test(total_episodes=2, seed=0)
    env.close()
    assert len(res) == 2
    assert all(r['level_seed'] == 5 and r['success'] in (0, 1) for r in res)
