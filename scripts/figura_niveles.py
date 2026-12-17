"""Figura de la memoria con el juego Maze (docs/figuras/fig0_niveles.pdf y .png).

Cuatro paneles:
  a) lo que ve el agente: la observación de 64 x 64 píxeles de un nivel;
  b) y c) dos niveles más, a 512 x 512 (la imagen que muestra Procgen al jugar),
     para que se vea que tamaño y forma cambian de un nivel a otro;
  d) el recorrido del modelo final (P9) en un laberinto nuevo, con la acción
     más probable (política voraz).
Con --portada genera además la imagen de la portada (docs/figuras/portada_mosaico.png):
12 laberintos nuevos consecutivos con el recorrido de P9 (naranja si llega, rojo si no).

La posición del ratón en cada paso se saca de las propias imágenes: en Maze
solo se mueve el ratón, así que el fondo es el valor más frecuente de cada
píxel a lo largo del episodio, y el ratón es lo que se diferencia de ese fondo.

Uso (desde la raíz del proyecto):
    python -m scripts.figura_niveles
    python -m scripts.figura_niveles --modelo results/ppo_ilimitados_ajuste/20261213-131303/models/ppo_seed0.pt
"""
import argparse
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

import envs  # noqa: F401  (registra Procgen-v0)
from agents.ppo_agent import PPOAgent

RAIZ = Path(__file__).resolve().parents[1]
MODELO = RAIZ / 'results/ppo_ilimitados_ajuste/20261213-131303/models/ppo_seed0.pt'
CONFIG = RAIZ / 'configs/ppo_ilimitados_ajuste.yaml'
SALIDA = RAIZ / 'docs/figuras'


def nivel(level_seed):
    """Devuelve (observación 64x64x3, imagen 512x512x3) del inicio de un nivel."""
    env = gym.make('Procgen-v0', env_name='maze', distribution_mode='easy',
                   start_level=level_seed, num_levels=1, render_mode='rgb_array')
    obs, _ = env.reset(seed=0)
    grande = env.render()
    env.close()
    return obs.transpose(1, 2, 0), grande


def recorrido(agente, level_seed, max_pasos=500):
    """Juega un episodio voraz en un nivel y devuelve (imagen inicial 512, lista de (x, y), pasos, éxito)."""
    env = gym.make('Procgen-v0', env_name='maze', distribution_mode='easy',
                   start_level=level_seed, num_levels=1, render_mode='rgb_array')
    obs, _ = env.reset(seed=0)
    marcos = [env.render()]
    exito, pasos = False, 0
    for pasos in range(1, max_pasos + 1):
        with torch.no_grad():
            dist = agente.policy_net.distribution(torch.as_tensor(obs[None]))
            accion = int(dist.probs.argmax(1).item())
        obs, _, terminated, truncated, _ = env.step(accion)
        if terminated or truncated:
            exito = terminated
            break
        marcos.append(env.render())
    env.close()

    pila = np.stack(marcos).astype(np.int16)                       # (T, H, W, 3)
    # Fondo = valor más frecuente de cada píxel (la mediana basta: el ratón ocupa
    # cada casilla durante pocos pasos)
    fondo = np.median(pila, axis=0)
    puntos = []
    for m in pila:
        dif = np.abs(m - fondo).sum(axis=2) > 60
        ys, xs = np.nonzero(dif)
        if len(xs):
            puntos.append((xs.mean(), ys.mean()))
    return marcos[0], puntos, pasos, exito


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--modelo', default=str(MODELO))
    p.add_argument('--niveles', type=int, nargs=3, default=[3, 21, 47],
                   help='semillas de los niveles de los paneles a, b y c')
    p.add_argument('--nuevo', type=int, default=1_000_017,
                   help='semilla del laberinto nuevo del panel d (fuera de los niveles 0-199)')
    p.add_argument('--portada', action='store_true',
                   help='genera también la imagen de la portada (mosaico de 12 laberintos)')
    p.add_argument('--primero', type=int, default=1_000_017,
                   help='semilla del primer laberinto del mosaico (se usan 12 consecutivas)')
    a = p.parse_args()

    cfg = yaml.safe_load(open(CONFIG, encoding='utf-8'))
    env = gym.make('Procgen-v0', env_name='maze', distribution_mode='easy')
    agente = PPOAgent(environment=env, params={**cfg['agent']['params'], 'seed': 0})
    agente.read_model(a.modelo)
    env.close()

    obs_a, _ = nivel(a.niveles[0])
    _, grande_b = nivel(a.niveles[1])
    _, grande_c = nivel(a.niveles[2])
    inicio_d, puntos, pasos, exito = recorrido(agente, a.nuevo)

    fig, ejes = plt.subplots(1, 4, figsize=(10, 2.6))
    ejes[0].imshow(obs_a, interpolation='nearest')
    ejes[0].set_title('a) Lo que ve el agente (64×64)', fontsize=10.5)
    ejes[1].imshow(grande_b)
    ejes[1].set_title(f'b) Nivel {a.niveles[1]}', fontsize=10.5)
    ejes[2].imshow(grande_c)
    ejes[2].set_title(f'c) Nivel {a.niveles[2]}', fontsize=10.5)
    ejes[3].imshow(inicio_d)
    if puntos:
        xs, ys = zip(*puntos)
        ejes[3].plot(xs, ys, color='#ff7f0e', lw=2.2, alpha=0.9)
        ejes[3].plot(xs[0], ys[0], 'o', color='white', mec='black', ms=6)
    resultado = f'{pasos} pasos' if exito else 'sin llegar'
    ejes[3].set_title(f'd) P9, laberinto nuevo ({resultado})', fontsize=10.5)
    for e in ejes:
        e.set_xticks([])
        e.set_yticks([])
    fig.tight_layout(pad=0.3)
    SALIDA.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(SALIDA / f'fig0_niveles.{ext}', dpi=200, bbox_inches='tight')
    print(f'Figura guardada en {SALIDA}/fig0_niveles.pdf (panel d: {resultado}, {len(puntos)} posiciones)')
    if a.portada:
        portada(agente, a.primero)



def portada(agente, primero, filas=3, columnas=4):
    """Mosaico de laberintos nuevos consecutivos con el recorrido voraz de P9."""
    fig, ejes = plt.subplots(filas, columnas, figsize=(2 * columnas, 2 * filas))
    llega = 0
    for k, eje in enumerate(ejes.flat):
        inicio, puntos, pasos, exito = recorrido(agente, primero + k)
        llega += exito
        eje.imshow(inicio)
        if puntos:
            xs, ys = zip(*puntos)
            color = '#ff7f0e' if exito else '#d62728'
            eje.plot(xs, ys, color=color, lw=2.2, alpha=0.9)
            if exito:  # en los bucles la salida no se detecta bien: solo se marca en los éxitos
                eje.plot(xs[0], ys[0], 'o', color='white', mec='black', ms=5)
        eje.set_axis_off()
    fig.subplots_adjust(wspace=0.04, hspace=0.04, left=0, right=1, top=1, bottom=0)
    fig.savefig(SALIDA / 'portada_mosaico.png', dpi=200, bbox_inches='tight', pad_inches=0)
    print(f'Portada guardada en {SALIDA}/portada_mosaico.png: llega en {llega} de {filas * columnas}')


if __name__ == '__main__':
    main()
