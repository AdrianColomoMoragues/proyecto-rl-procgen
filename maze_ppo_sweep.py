"""
    Barrido de dos hiperparámetros de PPO (como taxi_q_learning_train_opt.py de la práctica 1).
    Rejilla completa: para cada pareja de valores se entrena un PPOAgent desde cero en los
    10 niveles, se evalúa y se guarda una fila en sweep.csv. Al final, dos mapas de calor:
        1. éxito en la evaluación (¿quién aprende?);
        2. éxito medio durante todo el entrenamiento (¿quién aprende antes?).

    Guarda en results/ppo_barrido/<fecha-hora>/: config.json, sweep.csv (una fila por
    combinación), curves.csv (una fila por actualización de cada combinación) y barrido.html.

    Si se corta, se puede continuar: las combinaciones que ya están en sweep.csv se saltan.

    Uso:  python maze_ppo_sweep.py                                        (barrido completo, ~7 h)
          python maze_ppo_sweep.py --steps 16384                          (prueba corta: 1 actualización)
          python maze_ppo_sweep.py --continuar results/ppo_barrido/<fecha-hora>
          python maze_ppo_sweep.py --solo-grafica results/ppo_barrido/<fecha-hora>
"""
import argparse
import csv
import gc
import json
import time
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')  # avisos del gym antiguo

import gymnasium as gym
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch
from plotly.subplots import make_subplots

import envs  # registra Procgen-v0
from agents.ppo_agent import PPOAgent
from envs.procgen_vec_env import ProcgenVecEnv
from utils.config import load_config
from utils.evaluation import summarize
from utils.results import make_run_dir, save_config


def append_row(path, row):
    """Añade una fila a un CSV (con cabecera si el archivo es nuevo). Permite continuar el barrido."""
    new = not path.exists()
    with open(path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            writer.writeheader()
        writer.writerow(row)


def train_and_evaluate(config, params, seed):
    """Entrena un PPOAgent con estos params y lo evalúa en los niveles de entrenamiento."""
    environment = ProcgenVecEnv(num_envs=config['train']['num_envs'],
                                **config['env'], **config['train']['levels'])
    agent = PPOAgent(environment=environment, params={**params, 'seed': seed})
    start = time.time()
    results_train = agent.train(total_steps=config['train']['total_steps'])
    environment.close()

    successes = [r['success'] for r in results_train] or [float('nan')]   # nan si ningún episodio terminó
    last = successes[-max(1, len(successes) // 10):]
    agent.env = gym.make('Procgen-v0', **config['env'], **config['eval']['train_levels'])
    results_test = agent.test(total_episodes=config['eval']['episodes'], seed=seed)
    agent.env.close()
    s = summarize(results_test)

    row = {'success_eval': s['success_rate'],                 # éxito en la evaluación (100 ep.)
           'steps_eval': s['mean_steps'],
           'steps_success_eval': s['mean_steps_success'],
           'success_final_train': float(np.mean(last)),       # último 10 % del entrenamiento
           'success_mean_train': float(np.mean(successes)),   # media de todo el entrenamiento
           'entropy_final': agent.updates[-1]['entropy'],
           'episodes': len(results_train),
           'time_s': round(time.time() - start, 1)}
    curves = agent.updates
    del agent                                                 # liberar la GPU antes de la siguiente
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return row, curves


def plot_sweep(run_dir, names):
    """Dos mapas de calor (filas: primer hiperparámetro; columnas: segundo) en barrido.html."""
    data = pd.read_csv(run_dir / 'sweep.csv')
    rows, cols = names
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                        subplot_titles=('Éxito en la evaluación (100 episodios, 10 niveles)',
                                        'Éxito medio durante el entrenamiento'))
    for k, metric in enumerate(['success_eval', 'success_mean_train'], start=1):
        table = data.pivot_table(index=rows, columns=cols, values=metric, dropna=False)
        fig.add_trace(go.Heatmap(z=table.values, x=[str(c) for c in table.columns],
                                 y=[str(r) for r in table.index], zmin=0, zmax=1,
                                 colorscale='Viridis', showscale=(k == 2),
                                 text=[['' if np.isnan(v) else f'{v:.0%}' for v in fila] for fila in table.values],
                                 texttemplate='%{text}', hovertemplate=f'{rows}=%{{y}}<br>{cols}=%{{x}}<br>%{{z:.2f}}<extra></extra>'),
                      row=1, col=k)
        fig.update_xaxes(title_text=cols, type='category', row=1, col=k)
        fig.update_yaxes(title_text=rows, type='category', row=1, col=k)
    fig.update_layout(title=f'Barrido de PPO · {rows} × {cols} · Procgen Maze, 10 niveles',
                      height=520, width=1150)
    out = run_dir / 'barrido.html'
    fig.write_html(out, include_plotlyjs='cdn')
    print('Gráfica en', out)


def sweep_ppo(config_file='configs/ppo_barrido.yaml', total_steps=None, run_dir=None):
    config = load_config(config_file)
    if total_steps is not None:                  # para pruebas cortas
        config['train']['total_steps'] = total_steps
    (name_1, values_1), (name_2, values_2) = config['sweep'].items()
    if run_dir is None:
        run_dir = make_run_dir(config['experiment'])
        save_config(run_dir, config)
    run_dir = Path(run_dir)
    print('Resultados en', run_dir)

    done = set()                                 # combinaciones ya hechas (para continuar)
    if (run_dir / 'sweep.csv').exists():
        old = pd.read_csv(run_dir / 'sweep.csv')
        done = {(a, b, s) for a, b, s in zip(old[name_1], old[name_2], old['seed'])}

    total = len(values_1) * len(values_2) * len(config['seeds'])
    n = 0
    for seed in config['seeds']:
        for v1 in values_1:
            for v2 in values_2:
                n += 1
                if (v1, v2, seed) in done:
                    print(f'[{n}/{total}] {name_1}={v1} {name_2}={v2} semilla {seed}: ya hecha')
                    continue
                print(f'\n[{n}/{total}] {name_1}={v1} {name_2}={v2} semilla {seed}')
                params = {**config['agent']['params'], name_1: v1, name_2: v2}
                row, curves = train_and_evaluate(config, params, seed)
                append_row(run_dir / 'sweep.csv', {name_1: v1, name_2: v2, 'seed': seed, **row})
                for c in curves:
                    append_row(run_dir / 'curves.csv', {name_1: v1, name_2: v2, 'seed': seed, **c})
                print(f"éxito evaluación {row['success_eval']:.0%} | éxito medio entrenando "
                      f"{row['success_mean_train']:.0%} | entropía final {row['entropy_final']:.2f} | "
                      f"{row['time_s']:.0f} s")
    plot_sweep(run_dir, (name_1, name_2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/ppo_barrido.yaml')
    parser.add_argument('--steps', type=int, default=None, help='sustituye train.total_steps')
    parser.add_argument('--continuar', default=None, help='carpeta de un barrido cortado')
    parser.add_argument('--solo-grafica', default=None, help='solo rehacer barrido.html')
    args = parser.parse_args()
    if args.solo_grafica:
        cfg = json.loads((Path(args.solo_grafica) / 'config.json').read_text(encoding='utf-8'))['config']
        plot_sweep(Path(args.solo_grafica), tuple(cfg['sweep']))
    else:
        sweep_ppo(args.config, args.steps, args.continuar)
