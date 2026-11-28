"""Medir la velocidad del entrenamiento de DQN por partes (dónde se va el tiempo).

Uso:  python -m scripts.medir_velocidad
      python -m scripts.medir_velocidad --buffer 50000      (comparar tamaños de memoria)

Mide, por separado:
  1) el entorno solo (step con acciones al azar),
  2) act: elegir la acción con la red (una imagen),
  3) sample: sortear un minilote de la memoria y apilarlo,
  4) update completo: sample + pasar a la GPU + objetivo + gradiente,
  5) el bucle de entrenamiento real (agent.train) durante unos miles de pasos.
"""
import argparse
import time
import warnings

warnings.filterwarnings('ignore')

import numpy as np
import torch

from agents.dqn_agent import DQNAgent
from envs.procgen_wrapper import ProcgenEnv


def cronometrar(funcion, repeticiones):
    """Segundos por llamada (con sincronización de la GPU para medir bien)."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    inicio = time.perf_counter()
    for _ in range(repeticiones):
        funcion()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.perf_counter() - inicio) / repeticiones


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--buffer', type=int, default=100000, help='transiciones en la memoria')
    parser.add_argument('--batch', type=int, default=128)
    parser.add_argument('--double', action='store_true')
    parser.add_argument('--pasos-train', type=int, default=6000)
    args = parser.parse_args()

    env = ProcgenEnv(env_name='maze', num_levels=10, start_level=0)
    params = {'network': 'impala', 'batch_size': args.batch, 'buffer_capacity': args.buffer,
              'double_dqn': args.double, 'learning_starts': 1000, 'train_freq': 4, 'seed': 0}
    agent = DQNAgent(env, params)
    print(f'dispositivo: {agent.device} | memoria: {args.buffer} | minilote: {args.batch} | double: {args.double}')

    # 1) Entorno solo
    obs, _ = env.reset(seed=0)
    rng = np.random.default_rng(0)

    def paso_entorno():
        nonlocal obs
        obs, r, te, tr, _ = env.step(int(rng.integers(4)))
        if te or tr:
            obs, _ = env.reset()
    t_env = cronometrar(paso_entorno, 3000)

    # 2) act con la red (ε = 0: siempre pasa por la red)
    t_act = cronometrar(lambda: agent.act(obs, epsilon=0.0), 1000)

    # Llenar la memoria hasta su capacidad (con imágenes reales del entorno)
    print('llenando la memoria...', flush=True)
    imagenes = []
    for _ in range(2000):
        paso_entorno()
        imagenes.append(obs.copy())
    while len(agent.buffer) < args.buffer:
        i = len(agent.buffer) % len(imagenes)
        agent.buffer.push(imagenes[i], int(rng.integers(4)), 0.0, imagenes[(i + 1) % len(imagenes)], False)

    # 3) sample solo y 4) update completo
    t_sample = cronometrar(lambda: agent.buffer.sample(args.batch), 200)
    t_update = cronometrar(agent.update, 200)

    # 5) Bucle real de entrenamiento (memoria nueva, como en un entrenamiento de verdad)
    agent = DQNAgent(env, params)
    inicio = time.perf_counter()
    agent.train(args.pasos_train)
    t_train = (time.perf_counter() - inicio) / args.pasos_train

    print('\nTiempo por llamada')
    print(f'  1) entorno (step)        {t_env * 1000:7.2f} ms  -> {1 / t_env:7.0f} pasos/s')
    print(f'  2) act (red, 1 imagen)   {t_act * 1000:7.2f} ms')
    print(f'  3) sample ({args.batch} de {args.buffer}) {t_sample * 1000:7.2f} ms')
    print(f'  4) update completo       {t_update * 1000:7.2f} ms  (uno cada 4 pasos)')
    estimado = t_env + t_act + t_update / 4
    print(f'  estimado por paso        {estimado * 1000:7.2f} ms  -> {1 / estimado:7.0f} pasos/s')
    print(f'  5) bucle real (train)    {t_train * 1000:7.2f} ms  -> {1 / t_train:7.0f} pasos/s')


if __name__ == '__main__':
    main()
