"""
    Memoria de repetición (replay buffer) para DQN.
    Misma clase que en la práctica 2 (ReplayBuffer con push / sample / __len__),
    con dos cambios: guarda 'terminated' (no 'done') y tiene su propia semilla.
"""
import random
from collections import deque

import numpy as np


class ReplayBuffer:
    def __init__(self, capacity=50000, seed=None):
        # deque con maxlen: al llenarse, cada experiencia nueva expulsa a la más antigua
        self.buffer = deque(maxlen=capacity)
        self.rng = random.Random(seed)  # generador propio: sorteos reproducibles

    def push(self, state, action, reward, next_state, terminated, n_steps=1):
        """Guarda una transición (s, a, r, s', terminated, n).

        Con multi-step, 'reward' es la suma descontada de n recompensas y
        'next_state' es el estado n pasos después; n_steps = cuántos pasos se sumaron.
        """
        self.buffer.append((state, action, reward, next_state, terminated, n_steps))

    def sample(self, batch_size):
        """Sortea batch_size transiciones al azar y las devuelve como arrays de numpy."""
        samples = self.rng.sample(self.buffer, batch_size)  # sin repetición
        states, actions, rewards, next_states, terminateds, n_steps = zip(*samples)
        return (np.array(states),                          # (B, 3, 64, 64) uint8
                np.array(actions, dtype=np.int64),         # (B,)
                np.array(rewards, dtype=np.float32),       # (B,)
                np.array(next_states),                     # (B, 3, 64, 64) uint8
                np.array(terminateds, dtype=np.float32),   # (B,) 1.0 si s' es terminal
                np.array(n_steps, dtype=np.float32))       # (B,) pasos sumados (1 sin multi-step)

    def __len__(self):
        return len(self.buffer)