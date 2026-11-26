"""
    Entrenamiento de DQN en Procgen Maze.
    Para cada semilla: entrena, guarda el modelo y evalúa en modo voraz en los
    niveles de entrenamiento y en niveles nuevos. Guarda en results/<experimento>/<fecha-hora>/:
        config.json, train.csv (un episodio por fila), eval.csv, summary.json y models/*.pt

    Uso:  python maze_dqn_train.py
          python maze_dqn_train.py --steps 5000      (prueba corta)
"""
import argparse
import time
import warnings

warnings.filterwarnings('ignore')  # avisos del gym antiguo

import gymnasium as gym
import numpy as np

import envs  # registra Procgen-v0
from agents.dqn_agent import DQNAgent
from utils.config import load_config
from utils.evaluation import summarize, summarize_seeds
from utils.results import CSVLogger, make_run_dir, save_config, save_json


def train_dqn(config_file='configs/dqn_maze.yaml', total_steps=None):
    config = load_config(config_file)
    if total_steps is not None:                  # para pruebas cortas
        config['train']['total_steps'] = total_steps
    run_dir = make_run_dir(config['experiment'])
    save_config(run_dir, config)
    (run_dir / 'models').mkdir()
    print('Resultados en', run_dir)

    splits = {'train': config['eval']['train_levels'], 'test': config['eval']['test_levels']}
    eval_per_seed = {split: [] for split in splits}
    train_per_seed = []
    start = time.time()

    with CSVLogger(run_dir / 'train.csv') as train_log, CSVLogger(run_dir / 'eval.csv') as eval_log:
        for seed in config['seeds']:
            # 1) Entrenar
            environment = gym.make('Procgen-v0', **config['env'], **config['train']['levels'])
            params = {**config['agent']['params'], 'seed': seed}
            agent = DQNAgent(environment=environment, params=params)
            print(f'\nsemilla {seed} | dispositivo {agent.device}')
            results_train = agent.train(total_steps=config['train']['total_steps'])
            environment.close()
            for result in results_train:
                train_log.write({'seed': seed, **result})
            agent.save_model(run_dir / 'models' / f'dqn_seed{seed}.pt')

            # Éxito en el último 10 % de episodios de entrenamiento (con exploración)
            last = results_train[-max(1, len(results_train) // 10):]
            train_per_seed.append({'episodes': len(results_train),
                                   'final_success_rate': float(np.mean([r['success'] for r in last]))})

            # 2) Evaluar en modo voraz (ε = 0) en cada conjunto de niveles
            for split, levels in splits.items():
                agent.env = gym.make('Procgen-v0', **config['env'], **levels)
                print(f'test voraz | {split}')
                results_test = agent.test(total_episodes=config['eval']['episodes'], seed=seed)
                agent.env.close()
                for result in results_test:
                    eval_log.write({'split': split, 'seed': seed, **result})
                eval_per_seed[split].append(summarize(results_test))

    summary = {'train_final': summarize_seeds(train_per_seed)}
    for split in splits:
        summary[split] = summarize_seeds(eval_per_seed[split])
    summary['tiempo_s'] = round(time.time() - start, 1)
    save_json(run_dir / 'summary.json', summary)

    print('\nResumen de la evaluación voraz (media ± desviación entre semillas)')
    for split in splits:
        s = summary[split]
        print(f"{split:5}: éxito {s['success_rate']['mean']:.1%} ± {s['success_rate']['std']:.1%} | "
              f"pasos {s['mean_steps']['mean']:.0f} ± {s['mean_steps']['std']:.0f}")
    print('Tiempo:', summary['tiempo_s'], 's')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/dqn_maze.yaml')
    parser.add_argument('--steps', type=int, default=None, help='sustituye train.total_steps')
    args = parser.parse_args()
    train_dqn(args.config, args.steps)