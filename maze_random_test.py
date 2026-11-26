"""
    Baseline aleatorio en Procgen Maze.
    Juega con el agente aleatorio en los niveles de entrenamiento (200) y en niveles
    nuevos (ilimitados), con varias semillas, y guarda los resultados en
    results/<experimento>/<fecha-hora>/ (config.json, episodes.csv, summary.json).

    Uso:  python maze_random_test.py
"""

import time
import warnings

warnings.filterwarnings('ignore')  # avisos del gym antiguo

import gymnasium as gym

import envs  # registra Procgen-v0
from agents.random_agent import RandomAgent
from utils.config import load_config
from utils.evaluation import summarize, summarize_seeds
from utils.results import CSVLogger, make_run_dir, save_config, save_json

"""
    Baseline aleatorio en Procgen Maze.
    Juega con el agente aleatorio en los niveles de entrenamiento (200) y en niveles
    nuevos (ilimitados), con varias semillas, y guarda los resultados en
    results/<experimento>/<fecha-hora>/ (config.json, episodes.csv, summary.json).

    Uso:  python maze_random_test.py
"""
import time
import warnings

warnings.filterwarnings('ignore')  # avisos del gym antiguo

import gymnasium as gym

import envs  # registra Procgen-v0
from agents.random_agent import RandomAgent
from utils.config import load_config
from utils.evaluation import summarize, summarize_seeds
from utils.results import CSVLogger, make_run_dir, save_config, save_json


def test_random(config_file='configs/random.yaml'):
    config = load_config(config_file)
    run_dir = make_run_dir(config['experiment'])
    save_config(run_dir, config)
    print('Resultados en', run_dir)

    total_episodes = config['eval']['episodes']
    splits = {'train': config['eval']['train_levels'],   # 200 niveles de entrenamiento
              'test': config['eval']['test_levels']}     # niveles nuevos (ilimitados)
    summary = {}
    start = time.time()

    with CSVLogger(run_dir / 'episodes.csv') as log:
        for split, levels in splits.items():
            per_seed = []
            for seed in config['seeds']:
                environment = gym.make('Procgen-v0', **config['env'], **levels)
                agent = RandomAgent(environment=environment, params={'seed': seed})
                print(f'{split} | semilla {seed}')
                results_test = agent.test(total_episodes=total_episodes)
                environment.close()

                for result in results_test:
                    log.write({'split': split, 'seed': seed, **result})
                per_seed.append(summarize(results_test))
            summary[split] = summarize_seeds(per_seed)

    summary['tiempo_s'] = round(time.time() - start, 1)
    save_json(run_dir / 'summary.json', summary)

    print('\nResumen (media ± desviación típica entre semillas)')
    for split in splits:
        s = summary[split]
        print(f"{split:5}: éxito {s['success_rate']['mean']:.1%} ± {s['success_rate']['std']:.1%} | "
              f"recompensa {s['mean_reward']['mean']:.2f} ± {s['mean_reward']['std']:.2f} | "
              f"pasos {s['mean_steps']['mean']:.0f} ± {s['mean_steps']['std']:.0f}")
    print('Tiempo:', summary['tiempo_s'], 's')


if __name__ == '__main__':
    test_random()