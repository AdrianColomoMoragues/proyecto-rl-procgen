"""
    Ver jugar al agente DQN entrenado (como lunar_lander_test.py de la práctica).
    Carga el modelo de una ejecución de maze_dqn_train.py y juega en una ventana
    con la política voraz (ε = 0).

    Uso:  python maze_dqn_test.py                                   (última ejecución de IMPALA, su nivel)
          python maze_dqn_test.py --niveles test                    (laberintos que no ha visto)
          python maze_dqn_test.py --episodios 5 --fps 5             (más episodios, más despacio)
          python maze_dqn_test.py --run results/dqn_maze_nivel5/20261126-212425   (otra ejecución)
"""
import argparse
import json
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')  # avisos del gym antiguo

import gymnasium as gym

import envs  # registra Procgen-v0
from agents.dqn_agent import DQNAgent
from utils.evaluation import summarize


def last_run(experiment):
    """Carpeta más reciente de results/<experiment>/ que tenga modelo entrenado."""
    runs = sorted(Path('results', experiment).glob('*/models/dqn_seed*.pt'))
    if not runs:
        raise FileNotFoundError(f'No hay modelos en results/{experiment}/')
    return runs[-1].parents[1]


def test_dqn(run_dir, niveles='train', total_episodes=3, fps=8, seed=0):
    run_dir = Path(run_dir)
    config = json.loads((run_dir / 'config.json').read_text(encoding='utf-8'))['config']
    levels = config['eval']['train_levels'] if niveles == 'train' else config['eval']['test_levels']
    print(f'Ejecución: {run_dir} | red: {config["agent"]["params"].get("network", "nature")} | niveles: {niveles} {levels}')

    environment = gym.make('Procgen-v0', **config['env'], **levels,
                           render_mode='human', render_fps=fps)
    agent = DQNAgent(environment=environment, params={**config['agent']['params'], 'seed': seed})
    agent.read_model(run_dir / 'models' / f'dqn_seed{seed}.pt')
    print('Testing mode!')
    results_test = agent.test(total_episodes=total_episodes, seed=seed)
    environment.close()

    for r in results_test:
        fin = 'llega al queso' if r['success'] else 'se acaba el tiempo'
        print(f"episodio {r['episode']}: nivel {r['level_seed']} | pasos {r['steps']} | {fin}")
    s = summarize(results_test)
    print(f"éxito {s['success_rate']:.0%} | pasos medios {s['mean_steps']:.0f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default=None, help='carpeta de la ejecución (por defecto, la última de IMPALA)')
    parser.add_argument('--niveles', choices=['train', 'test'], default='train')
    parser.add_argument('--episodios', type=int, default=3)
    parser.add_argument('--fps', type=int, default=8, help='pasos por segundo en la ventana')
    args = parser.parse_args()
    run_dir = args.run or last_run('dqn_impala_nivel5')
    test_dqn(run_dir, args.niveles, args.episodios, args.fps)