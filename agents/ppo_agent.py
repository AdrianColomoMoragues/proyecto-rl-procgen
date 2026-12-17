"""PPO (Proximal Policy Optimization) para Procgen Maze.

Sigue el Tema 7 parte 2 (Gradiente de política, actor-crítico y PPO):
    * generalized_advantage_estimation: "Código de GAE" (apartado 6);
    * PPOAgent: "Código de PPO" (apartado 7): act, update, update_actor, update_critic.
Diferencia con las diapositivas: se juegan N laberintos a la vez (ProcgenVecEnv),
así que el lote tiene forma (n_steps, num_envs) en lugar de una sola lista.
"""
import time

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from agents.networks import NETWORKS   # las mismas redes que DQN


def generalized_advantage_estimation(rewards, values, dones, gamma, lam, last_value):
    """Ventajas con GAE (Schulman et al., 2016), para N entornos a la vez.

    Parámetros (T = pasos del rollout, N = entornos)
    ----------
    rewards : (T, N) recompensa r_(t+1) de cada paso.
    values : (T, N) V(s_t) del crítico, calculado al actuar (sin gradiente).
    dones : (T, N) 1 si el episodio terminó en ese paso (queso o 500 pasos).
    gamma, lam : γ y λ.
    last_value : (N,) V del estado donde se cortó el rollout.

    Devuelve las ventajas A_t, de forma (T, N).
    Los objetivos del crítico son  value_targets = advantages + values.
    """
    rewards = np.asarray(rewards, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    dones = np.asarray(dones, dtype=np.float32)

    advantages = np.zeros_like(rewards)
    A = np.zeros(rewards.shape[1], dtype=np.float32)        # A_(t+1) de cada entorno
    next_value = np.asarray(last_value, dtype=np.float32)  # V(s_(t+1)) de cada entorno
    for t in reversed(range(len(rewards))):
        non_terminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * non_terminal - values[t]
        A = delta + gamma * lam * non_terminal * A
        advantages[t] = A
        next_value = values[t]
    return advantages


def clipped_policy_loss(log_probabilities, old_log_probs, advantages, clip_epsilon):
    """Pérdida del actor de PPO: − media de mín(ρ·A, clip(ρ, 1 − ε, 1 + ε)·A).

    Es la diapositiva "Código de PPO: el paso del actor" separada en una función
    para poder comprobar los cuatro casos de "El mínimo, caso por caso".
    """
    ratio = torch.exp(log_probabilities - old_log_probs)          # ρ_t = π_θ / π_antigua
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon) * advantages
    return -torch.min(unclipped, clipped).mean()


class CategoricalPolicy(nn.Module):
    """Red de política (actor): imagen -> un logit por acción -> Categorical.

    Como CategoricalPolicy del Tema 7, pero con la red convolucional de agents/networks.py
    (IMPALA o Atari) en lugar de capas densas: sus n salidas son ahora logits.
    """

    def __init__(self, n_actions, network='impala'):
        super().__init__()
        self.net = NETWORKS[network](n_actions)

    def distribution(self, states):
        return Categorical(logits=self.net(states))

    def forward(self, states, actions):
        distribution = self.distribution(states)
        log_probabilities = distribution.log_prob(actions)
        return distribution, log_probabilities


class ValueNetwork(nn.Module):
    """Red de valor (crítico): imagen -> un solo número, V(s). La misma red con 1 salida."""

    def __init__(self, network='impala'):
        super().__init__()
        self.net = NETWORKS[network](1)

    def forward(self, states):
        return self.net(states).squeeze(-1)


class PPOAgent():
    def __init__(self, environment, params={}):
        self.env = environment                      # ProcgenVecEnv (N laberintos a la vez)
        self.action_size = self.env.action_space.n
        self.num_envs = getattr(self.env, 'num_envs', 1)
        # Hiperparámetros (nombres del Tema 7; valores por defecto del paper de Procgen)
        self.gamma = params.get('gamma', 0.999)
        self.lam = params.get('lam', 0.95)                      # λ de GAE
        self.learning_rate = params.get('learning_rate', 5e-4)  # α_θ (actor)
        self.value_learning_rate = params.get('value_learning_rate', self.learning_rate)  # α_φ
        self.n_steps = params.get('n_steps', 256)               # pasos por rollout y entorno
        self.n_epochs = params.get('n_epochs', 3)               # K pasadas por lote
        self.n_minibatches = params.get('n_minibatches', 8)
        self.clip_epsilon = params.get('clip_epsilon', 0.2)     # ε del recorte
        self.entropy_coef = params.get('entropy_coef', 0.01)    # bonus de entropía (0 = sin él)
        self.max_grad_norm = params.get('max_grad_norm', 0.5)
        self.seed = params.get('seed', None)
        self.network = params.get('network', 'impala')

        # Lote = n_steps x num_envs muestras, partido en n_minibatches minilotes
        self.batch_size = self.n_steps * self.num_envs
        self.minibatch_size = self.batch_size // self.n_minibatches

        # Semillas: misma semilla -> mismos pesos iniciales y mismos sorteos
        self.rng = np.random.default_rng(self.seed)
        if self.seed is not None:
            torch.manual_seed(self.seed)

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Actor π_θ y crítico V_φ: dos redes y dos optimizadores (Tema 7, apartado 6)
        self.policy_net = CategoricalPolicy(self.action_size, self.network).to(self.device)
        self.value_net = ValueNetwork(self.network).to(self.device)
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=self.learning_rate)
        self.value_optimizer = torch.optim.Adam(self.value_net.parameters(),
                                                lr=self.value_learning_rate)
        # para guardar resultados: un episodio por fila y una actualización por fila
        self.results = []
        self.updates = []

    # ---------------------------------------------------------------- actuar
    @torch.no_grad()
    def act(self, state, deterministic=False):
        """Una imagen (3,64,64) -> una acción. Sortea con π_θ (sample), como en el Tema 7.

        deterministic=True elige la acción más probable (para comparar con la voraz de DQN).
        """
        state_tensor = torch.as_tensor(state, device=self.device).unsqueeze(0)
        distribution = self.policy_net.distribution(state_tensor)
        if deterministic:
            return int(distribution.probs.argmax(dim=1).item())
        return int(distribution.sample().item())

    @torch.no_grad()
    def act_batch(self, states):
        """N imágenes (N,3,64,64) -> acciones, log π_antigua(a|s) y V(s), para el rollout."""
        states_tensor = torch.as_tensor(states, device=self.device)
        distribution = self.policy_net.distribution(states_tensor)
        actions = distribution.sample()
        log_probs = distribution.log_prob(actions)
        values = self.value_net(states_tensor)
        return actions.cpu().numpy(), log_probs.cpu().numpy(), values.cpu().numpy()

    # ------------------------------------------------------------- aprender
    def update_actor(self, states, actions, old_log_probs, advantages):
        """Un paso de gradiente del actor con el objetivo recortado de PPO."""
        distribution, log_probabilities = self.policy_net(states, actions)
        policy_loss = clipped_policy_loss(log_probabilities, old_log_probs, advantages,
                                          self.clip_epsilon)
        entropy = distribution.entropy().mean()
        loss = policy_loss - self.entropy_coef * entropy   # premiar no decidir demasiado pronto

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.max_grad_norm)
        self.optimizer.step()
        return policy_loss.item(), entropy.item()

    def update_critic(self, states, value_targets):
        """Un paso de gradiente del crítico: regresión de V(s) hacia y = A + V."""
        value_loss = ((self.value_net(states) - value_targets) ** 2).mean()

        self.value_optimizer.zero_grad()
        value_loss.backward()
        nn.utils.clip_grad_norm_(self.value_net.parameters(), self.max_grad_norm)
        self.value_optimizer.step()
        return value_loss.item()

    def update(self, batch):
        """Pasos 2 y 3 del pseudocódigo de PPO: GAE una vez y K pasadas por minilotes.

        batch: diccionario con arrays de forma (T, N, ...) recogidos en el rollout
        (states, actions, log_probs, values, rewards, dones) y last_value (N,).
        """
        # 2. GAE: una sola vez y sin gradiente
        advantages = generalized_advantage_estimation(
            batch['rewards'], batch['values'], batch['dones'],
            self.gamma, self.lam, batch['last_value'])
        value_targets = advantages + batch['values']

        # (T, N, ...) -> (T*N, ...): cada paso de cada entorno es una muestra del lote
        def to_tensor(x, dtype=None):
            x = np.asarray(x)
            return torch.as_tensor(x.reshape(-1, *x.shape[2:]), dtype=dtype, device=self.device)
        states = to_tensor(batch['states'])
        actions = to_tensor(batch['actions'], torch.int64)
        old_log_probs = to_tensor(batch['log_probs'], torch.float32)
        advantages = to_tensor(advantages, torch.float32)
        value_targets = to_tensor(value_targets, torch.float32)

        # 3. K pasadas por minilotes barajados
        n = len(states)
        indices = np.arange(n)
        policy_losses, value_losses, entropies = [], [], []
        for epoch in range(self.n_epochs):
            self.rng.shuffle(indices)
            for start in range(0, n, self.minibatch_size):
                idx = torch.as_tensor(indices[start:start + self.minibatch_size], device=self.device)
                policy_loss, entropy = self.update_actor(states[idx], actions[idx],
                                                         old_log_probs[idx], advantages[idx])
                value_loss = self.update_critic(states[idx], value_targets[idx])
                policy_losses.append(policy_loss)
                value_losses.append(value_loss)
                entropies.append(entropy)
        return {'policy_loss': float(np.mean(policy_losses)),
                'value_loss': float(np.mean(value_losses)),
                'entropy': float(np.mean(entropies))}

    def train(self, total_steps):
        """Bucle de PPO (Tema 7, "PPO, de un vistazo"): rollout de n_steps en los N
        entornos -> update -> descartar el lote. total_steps cuenta los pasos de TODOS
        los entornos (como los 25 M del paper)."""
        self.results, self.updates = [], []
        T, N = self.n_steps, self.num_envs
        n_updates = max(1, total_steps // self.batch_size)
        print(f'Training started! {n_updates} actualizaciones de {self.batch_size} pasos '
              f'({T} pasos x {N} entornos)', flush=True)

        # El lote: un hueco por paso del rollout y entorno (se sobrescribe en cada rollout)
        batch = {'states': np.zeros((T, N) + self.env.observation_space.shape, dtype=np.uint8),
                 'actions': np.zeros((T, N), dtype=np.int64),
                 'log_probs': np.zeros((T, N), dtype=np.float32),
                 'values': np.zeros((T, N), dtype=np.float32),
                 'rewards': np.zeros((T, N), dtype=np.float32),
                 'dones': np.zeros((T, N), dtype=np.float32)}

        states, info = self.env.reset(seed=self.seed)
        episode_rewards = np.zeros(N)
        episode, step = 0, 0
        start_time = time.time()
        for update in range(1, n_updates + 1):
            # 1. Recoger n_steps pasos en los N entornos con la política actual
            for t in range(T):
                actions, log_probs, values = self.act_batch(states)        # ① act
                next_states, rewards, terminated, truncated, info = self.env.step(actions)  # ②
                # Fin del episodio por llegar al queso (terminated) o por los 500 pasos
                # (truncated). Simplificación: los dos se tratan como final, así que en el
                # truncado GAE no estima con V lo que faltaba (lo explica la memoria, §2).
                dones = terminated | truncated
                batch['states'][t] = states                                 # ③ guardar
                batch['actions'][t] = actions
                batch['log_probs'][t] = log_probs
                batch['values'][t] = values
                batch['rewards'][t] = rewards
                batch['dones'][t] = dones
                step += N
                episode_rewards += rewards
                # episodios terminados en este paso (el entorno ya ha pasado al nivel siguiente)
                for i in np.flatnonzero(dones):
                    self.results.append({'episode': episode, 'step': step, 'env': int(i),
                                         'level_seed': int(info['level_seed'][i]),
                                         'reward': float(episode_rewards[i]),
                                         'steps': int(info['steps'][i]),
                                         'success': int(terminated[i])})
                    episode += 1
                    episode_rewards[i] = 0.0
                states = next_states

            # V del estado donde se corta el rollout (para GAE)
            with torch.no_grad():
                batch['last_value'] = self.value_net(
                    torch.as_tensor(states, device=self.device)).cpu().numpy()

            # 2 y 3. Aprender del lote (y descartarlo: el siguiente rollout lo sobrescribe)
            stats = self.update(batch)
            recent = self.results[-100:]
            success = np.mean([r['success'] for r in recent]) if recent else float('nan')
            speed = step / (time.time() - start_time)
            self.updates.append({'update': update, 'step': step, 'episodes': episode,
                                 'success_100': float(success), **stats,
                                 'steps_per_s': float(speed)})
            print(f"Step {step:9d} | Update {update:4d}/{n_updates} | Episodes {episode:6d} | "
                  f"Success(100) {success:.2f} | Entropy {stats['entropy']:.3f} | "
                  f"{speed:6.0f} steps/s", end='\r')
        print("\nTraining finished!")
        return self.results

    # ------------------------------------------------------------- evaluar
    def test(self, total_episodes, seed=None, deterministic=False):
        """Evaluación en UN entorno (ProcgenEnv), episodio a episodio, como DQNAgent.test.

        deterministic=False: sortea con π_θ, la política que ha aprendido PPO.
        deterministic=True: la acción más probable (equivalente a la voraz de DQN).
        """
        results_test = []
        for episode in range(total_episodes):
            state, info = self.env.reset(seed=seed if episode == 0 else None)
            level_seed = info['level_seed']
            total_reward = 0
            while True:
                action = self.act(state, deterministic=deterministic)
                next_state, reward, terminated, truncated, info = self.env.step(action)
                total_reward += reward
                if getattr(self.env, 'render_mode', None) == 'human':
                    time.sleep(.05)
                if terminated or truncated:
                    break
                state = next_state
            results_test.append({'episode': episode, 'level_seed': level_seed, 'reward': total_reward,
                                 'steps': info['steps'], 'success': int(terminated)})
            print(f"Episode {episode:4d} | Total reward: {total_reward:6.1f} | Steps: {info['steps']:3d}", end='\r')
        print()
        return results_test

    def save_model(self, filename):
        """Guarda las dos redes en un solo archivo."""
        torch.save({'policy_net': self.policy_net.state_dict(),
                    'value_net': self.value_net.state_dict()}, filename)

    def read_model(self, filename):
        checkpoint = torch.load(filename, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint['policy_net'])
        self.value_net.load_state_dict(checkpoint['value_net'])
