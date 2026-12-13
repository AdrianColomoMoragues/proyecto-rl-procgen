"""
    Entrenamiento de PPO en Procgen Maze (mismo esquema que maze_dqn_train.py).
    Para cada semilla: entrena con num_envs laberintos a la vez, guarda el modelo y evalúa
    en los niveles de entrenamiento y en niveles nuevos, con la política estocástica
    (la que aprende PPO) y con la acción más probable. Guarda en results/<experimento>/<fecha-hora>/:
        config.json, train.csv (un episodio por fila), updates.csv (una actualización
        por fila), eval.csv, summary.json y models/*.pt

    Uso:  python maze_ppo_train.py --config configs/ppo_nivel5.yaml
          python maze_ppo_train.py --config configs/ppo_nivel5.yaml --steps 50000   (prueba corta)
"""
import argparse
import time
import warnings

warnings.filterwarnings('ignore')  # avisos del gym antiguo

import gymnasium as gym
import numpy as np

import envs  # registra Procgen-v0
from agents.ppo_agent import PPOAgent
from envs.procgen_vec_env import ProcgenVecEnv
from utils.config import load_config
from utils.evaluation import summarize, summarize_seeds
from utils.results import CSVLogger, make_run_dir, save_config, save_json

# Cómo se elige la acción al evaluar: nombre en summary.json -> deterministic
POLICIES = {'sample': False, 'greedy': True}


def eval_key(split, policy):
    """Nombre en summary.json: 'train'/'test' para la política estocástica y 'train_greedy'..."""
    return split if policy == 'sample' else f'{split}_{policy}'


def train_ppo(config_file='configs/ppo_nivel5.yaml', total_steps=None):
    config = load_config(config_file)
    if total_steps is not None:                  # para pruebas cortas
        config['train']['total_steps'] = total_steps
    run_dir = make_run_dir(config['experiment'])
    save_config(run_dir, config)
    (run_dir / 'models').mkdir()
    print('Resultados en', run_dir)

    splits = {'train': config['eval']['train_levels'], 'test': config['eval']['test_levels']}
    eval_per_seed = {}
    train_per_seed = []
    start = time.time()

    with CSVLogger(run_dir / 'train.csv') as train_log, \
            CSVLogger(run_dir / 'updates.csv') as updates_log, \
            CSVLogger(run_dir / 'eval.csv') as eval_log:
        for seed in config['seeds']:
            # 1) Entrenar con num_envs laberintos a la vez
            environment = ProcgenVecEnv(num_envs=config['train']['num_envs'],
                                        step_penalty=config['train'].get('step_penalty', 0.0),
                                        **config['env'], **config['train']['levels'])
            params = {**config['agent']['params'], 'seed': seed}
            agent = PPOAgent(environment=environment, params=params)
            print(f'\nsemilla {seed} | dispositivo {agent.device}')
            init_model = config['train'].get('init_model')   # continuar desde un modelo ya entrenado
            if init_model:
                agent.read_model(init_model.format(seed=seed))
                print('pesos iniciales de', init_model.format(seed=seed))
            results_train = agent.train(total_steps=config['train']['total_steps'])
            environment.close()
            for result in results_train:
                train_log.write({'seed': seed, **result})
            for row in agent.updates:
                updates_log.write({'seed': seed, **row})
            agent.save_model(run_dir / 'models' / f'ppo_seed{seed}.pt')

            # Éxito en el último 10 % de episodios de entrenamiento
            last = results_train[-max(1, len(results_train) // 10):]
            train_per_seed.append({'episodes': len(results_train),
                                   'final_success_rate': float(np.mean([r['success'] for r in last]))})

            # 2) Evaluar en UN entorno, episodio a episodio (como DQN)
            for policy in config['eval'].get('policies', ['sample']):
                for split, levels in splits.items():
                    agent.env = gym.make('Procgen-v0', **config['env'], **levels)
                    print(f'test {policy} | {split}')
                    results_test = agent.test(total_episodes=config['eval']['episodes'], seed=seed,
                                              deterministic=POLICIES[policy])
                    agent.env.close()
                    for result in results_test:
                        eval_log.write({'split': split, 'policy': policy, 'seed': seed, **result})
                    eval_per_seed.setdefault(eval_key(split, policy), []).append(summarize(results_test))

    summary = {'train_final': summarize_seeds(train_per_seed)}
    for key, per_seed in eval_per_seed.items():
        summary[key] = summarize_seeds(per_seed)
    summary['tiempo_s'] = round(time.time() - start, 1)
    save_json(run_dir / 'summary.json', summary)

    print('\nResumen de la evaluación (media ± desviación entre semillas)')
    for key in eval_per_seed:
        s = summary[key]
        print(f"{key:13}: éxito {s['success_rate']['mean']:.1%} ± {s['success_rate']['std']:.1%} | "
              f"pasos {s['mean_steps']['mean']:.0f} ± {s['mean_steps']['std']:.0f}")
    print('Tiempo:', summary['tiempo_s'], 's')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/ppo_nivel5.yaml')
    parser.add_argument('--steps', type=int, default=None, help='sustituye train.total_steps')
    args = parser.parse_args()
    train_ppo(args.config, args.steps)
