"""
    Agente DQN para Procgen Maze (Tema 7 parte 1).
    Misma estructura que la clase QLearningDQN de la práctica 2, con la red en
    PyTorch y convolucional porque el estado es una imagen.
"""
import math
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn

from agents.replay_buffer import ReplayBuffer


class QNetwork(nn.Module):
    """Red de Mnih et al. (2015) adaptada a imágenes de 3 x 64 x 64.

    imagen (3, 64, 64) -> conv 32 8x8/4 -> conv 64 4x4/2 -> conv 64 3x3/1
                       -> densa 512 -> un Q-valor por acción (sin activación final)
    """

    def __init__(self, n_actions, in_channels=3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),  # (3,64,64) -> (32,15,15)
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),           # -> (64,6,6)
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),           # -> (64,4,4)
            nn.ReLU(),
            nn.Flatten(),                                         # -> 64*4*4 = 1024
        )
        self.head = nn.Sequential(
            nn.Linear(64 * 4 * 4, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions),                            # Q(s, a) para cada acción
        )

    def forward(self, x):
        x = x.float() / 255.0          # uint8 0-255 -> float 0-1 (normalizar la imagen)
        return self.head(self.conv(x))


class ResidualBlock(nn.Module):
    """Bloque residual: dos convoluciones 3x3 y se suma la entrada (x + F(x))."""

    def __init__(self, channels):
        super().__init__()
        self.conv0 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x):
        out = self.conv0(torch.relu(x))
        out = self.conv1(torch.relu(out))
        return x + out


class ConvSequence(nn.Module):
    """Convolución 3x3 -> max-pooling 3x3 con paso 2 (mitad de tamaño) -> 2 bloques residuales."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.res0 = ResidualBlock(out_channels)
        self.res1 = ResidualBlock(out_channels)

    def forward(self, x):
        x = self.pool(self.conv(x))
        return self.res1(self.res0(x))


class ImpalaQNetwork(nn.Module):
    """Red IMPALA (Espeholt et al., 2018), la que usa el paper de Procgen (Cobbe et al., 2020).

    imagen (3, 64, 64) -> 3 secuencias con 16, 32, 32 canales: 64 -> 32 -> 16 -> 8
                       -> densa 256 -> un Q-valor por acción
    """

    def __init__(self, n_actions, in_channels=3, depths=(16, 32, 32)):
        super().__init__()
        layers = []
        channels = in_channels
        for depth in depths:
            layers.append(ConvSequence(channels, depth))
            channels = depth
        self.conv = nn.Sequential(*layers, nn.ReLU(), nn.Flatten())   # -> 32*8*8 = 2048
        self.head = nn.Sequential(
            nn.Linear(channels * 8 * 8, 256),
            nn.ReLU(),
            nn.Linear(256, n_actions),
        )

    def forward(self, x):
        x = x.float() / 255.0
        return self.head(self.conv(x))


# Redes disponibles: se elige con params['network']
NETWORKS = {'nature': QNetwork, 'impala': ImpalaQNetwork}


class DQNAgent():
    def __init__(self, environment, params={}):
        self.env = environment
        self.action_size = self.env.action_space.n
        # Hiperparámetros (nombres de los apuntes del Tema 7)
        self.gamma = params.get('gamma', 0.99)
        self.learning_rate = params.get('learning_rate', 1e-4)
        self.batch_size = params.get('batch_size', 32)
        self.buffer_capacity = params.get('buffer_capacity', 50000)
        self.learning_starts = params.get('learning_starts', 1000)
        self.train_freq = params.get('train_freq', 1)
        self.target_update_freq = params.get('target_update_freq', 1000)   # C
        self.epsilon_start = params.get('epsilon_start', 1.0)
        self.epsilon_end = params.get('epsilon_end', 0.05)
        self.epsilon_decay_steps = params.get('epsilon_decay_steps', 20000)
        self.seed = params.get('seed', None)
        self.network = params.get('network', 'nature')       # 'nature' (Atari) o 'impala' (Procgen)
        self.double_dqn = params.get('double_dqn', False)    # True: objetivo de Double DQN
        self.n_step = params.get('n_step', 1)                # multi-step: recompensas reales antes de estimar

        # Semillas: misma semilla -> mismos pesos iniciales y mismas decisiones
        self.rng = np.random.default_rng(self.seed)
        if self.seed is not None:
            torch.manual_seed(self.seed)

        # GPU si la hay
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Red principal Q_θ y red objetivo Q_θ̄ (clon congelado)
        Network = NETWORKS[self.network]
        self.q_net = Network(self.action_size).to(self.device)
        self.target_net = Network(self.action_size).to(self.device)
        self.sync_target_network()
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=self.learning_rate)
        self.loss_function = nn.SmoothL1Loss()   # pérdida de Huber
        self.buffer = ReplayBuffer(self.buffer_capacity, seed=self.seed)
        # para guardar resultados
        self.results = []

    def epsilon(self, step):
        """ε con decaimiento exponencial por pasos: de epsilon_start a epsilon_end."""
        return self.epsilon_end + (self.epsilon_start - self.epsilon_end) * \
            math.exp(-step / self.epsilon_decay_steps)

    @torch.no_grad()
    def act(self, state, epsilon=0.0):
        """Política ε-voraz sobre la salida de la red (con epsilon=0: voraz)."""
        if self.rng.random() < epsilon:                      # explorar
            return int(self.rng.integers(self.action_size))
        state_tensor = torch.as_tensor(state, device=self.device).unsqueeze(0)  # (1, 3, 64, 64)
        q_values = self.q_net(state_tensor)                  # (1, 4)
        return int(torch.argmax(q_values, dim=1).item())     # explotar

    def update(self):
        """Un paso de aprendizaje: minilote -> objetivo -> pérdida -> gradiente."""
        if len(self.buffer) < self.learning_starts:
            return None                                      # aún no hay datos suficientes
        # d) sortear un minilote de la memoria y pasarlo a tensores
        states, actions, rewards, next_states, terminateds, n_steps = self.buffer.sample(self.batch_size)
        states = torch.as_tensor(states, device=self.device)
        actions = torch.as_tensor(actions, device=self.device)
        rewards = torch.as_tensor(rewards, device=self.device)
        next_states = torch.as_tensor(next_states, device=self.device)
        terminateds = torch.as_tensor(terminateds, device=self.device)
        discounts = self.gamma ** torch.as_tensor(n_steps, device=self.device)   # γ^n de cada fila
        # e) pasada 2: el objetivo, con la red objetivo (sin gradientes)
        with torch.no_grad():
            if self.double_dqn:
                # Double DQN: la red principal ELIGE la mejor acción de s'
                # y la red objetivo la VALORA (reduce la sobreestimación del max)
                next_actions = self.q_net(next_states).argmax(dim=1, keepdim=True)
                next_q = self.target_net(next_states).gather(1, next_actions).squeeze(1)
            else:
                # DQN: la red objetivo elige y valora a la vez (max)
                next_q = self.target_net(next_states).max(dim=1)[0]
            # multi-step: y = (r_1 + γ r_2 + ... + γ^(n-1) r_n) + γ^n · Q(s_n) · (1 - terminated)
            targets = rewards + discounts * next_q * (1 - terminateds)
        # e) pasada 1: la predicción Q_θ(s, a) de la acción tomada
        q_values = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        # f) la pérdida
        loss = self.loss_function(q_values, targets)
        # g) descenso de gradiente sobre la red principal
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_value_(self.q_net.parameters(), 100)
        self.optimizer.step()
        return loss.item()

    def sync_target_network(self):
        """h) θ̄ ← θ: copiar los pesos de la red principal a la red objetivo."""
        self.target_net.load_state_dict(self.q_net.state_dict())

    def _push_from_window(self, window, next_state, terminated):
        """Guarda la transición más antigua de la ventana con la suma descontada de sus recompensas."""
        n = len(window)
        n_step_reward = sum((self.gamma ** i) * window[i][2] for i in range(n))
        state, action, _ = window.popleft()
        self.buffer.push(state, action, n_step_reward, next_state, terminated, n)

    def train(self, total_steps):
        """Bucle de interacción de los apuntes (Código de DQN, 1 de 5), por pasos."""
        self.results = []
        print('Training started!', flush=True)
        state, info = self.env.reset(seed=self.seed)
        episode, episode_reward, losses = 0, 0.0, []
        window = deque()   # últimas n transiciones (s, a, r) aún sin guardar (multi-step)
        for step in range(1, total_steps + 1):
            # a) elegir la acción (ε-voraz; ε decae con step)
            epsilon = self.epsilon(step)
            action = self.act(state, epsilon)
            # b) ejecutarla en el entorno
            next_state, reward, terminated, truncated, info = self.env.step(action)
            episode_reward += reward
            # c) guardar la transición en la memoria (terminated, no done)
            #    con multi-step se guarda cuando ya se conocen n recompensas
            window.append((state, action, reward))
            if len(window) == self.n_step:
                self._push_from_window(window, next_state, terminated)
            if terminated or truncated:       # fin del episodio: guardar las que quedan
                while window:
                    self._push_from_window(window, next_state, terminated)
            # i) el agente sigue desde donde ha llegado
            state = next_state
            # d) a g) aprender de un minilote cada train_freq pasos
            if step % self.train_freq == 0:
                loss = self.update()
                if loss is not None:
                    losses.append(loss)
            # h) cada C pasos, copiar θ a la red objetivo
            if step % self.target_update_freq == 0:
                self.sync_target_network()
            # fin del episodio: guardar resultados y empezar otro
            if terminated or truncated:
                result = {'episode': episode, 'step': step, 'reward': episode_reward,
                          'steps': info['steps'], 'success': int(terminated),
                          'epsilon': epsilon,
                          'loss': float(np.mean(losses)) if losses else float('nan')}
                self.results.append(result)
                print(f"Step {step:7d} | Episode {episode:5d} | Reward {episode_reward:5.1f} | "
                      f"Steps {info['steps']:3d} | eps {epsilon:.3f} | loss {result['loss']:.4f}", end='\r')
                state, info = self.env.reset()
                episode, episode_reward, losses = episode + 1, 0.0, []
        print("\nTraining finished!")
        return self.results

    def test(self, total_episodes, seed=None, epsilon=0.0):
        """Evaluación con la política ε-voraz: con epsilon=0 es la voraz (por defecto).

        Con un ε pequeño (0,05, como Mnih et al. 2015) se rompen los bucles de la voraz.
        """
        results_test = []
        for episode in range(total_episodes):
            state, info = self.env.reset(seed=seed if episode == 0 else None)
            level_seed = info['level_seed']
            total_reward = 0
            while True:
                action = self.act(state, epsilon=epsilon)
                next_state, reward, terminated, truncated, info = self.env.step(action)
                total_reward += reward
                if self.env.render_mode == 'human':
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
        torch.save(self.q_net.state_dict(), filename)

    def read_model(self, filename):
        self.q_net.load_state_dict(torch.load(filename, map_location=self.device))
        self.sync_target_network()
