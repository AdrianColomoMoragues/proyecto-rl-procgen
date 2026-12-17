"""
    Redes convolucionales de los agentes (Tema 7; Tema 8, redes convolucionales).
    Las usan los dos métodos:
      * DQN (agents/dqn_agent.py): una salida por acción = Q(s, a);
      * PPO (agents/ppo_agent.py): con n salidas son los logits del actor y con 1 salida, V(s) del crítico.
    Las dos reciben la imagen (3, 64, 64) en uint8 y la pasan a [0, 1] dentro de forward.
"""
import torch
import torch.nn as nn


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
