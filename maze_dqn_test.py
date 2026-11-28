"""
    Ver jugar al agente DQN entrenado (como lunar_lander_test.py de la práctica).
    Carga el modelo de una ejecución de maze_dqn_train.py y juega en una ventana
    con la política voraz (ε = 0).

    Uso:  python maze_dqn_test.py                                   (última ejecución de IMPALA, su nivel)
          python maze_dqn_test.py --niveles test                    (laberintos que no ha visto)
          python maze_dqn_test.py --episodios 5 --fps 5             (más episodios, más despacio)
          python maze_dqn_test.py --run results/dqn_maze_nivel5/20261126-212425   (otra ejecución)
          python maze_dqn_test.py --epsilon 0.05                    (5 % de acciones al azar)
          python maze_dqn_test.py --sin-ventana --episodios 100     (solo números, rápido)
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


def test_dqn(run_dir, niveles='train', total_episodes=3, fps=8, seed=0, epsilon=0.0, ventana=True):
    run_dir = Path(run_dir)
    config = json.loads((run_dir / 'config.json').read_text(encoding='utf-8'))['config']
    levels = config['eval']['train_levels'] if niveles == 'train' else config['eval']['test_levels']
    print(f'Ejecución: {run_dir} | red: {config["agent"]["params"].get("network", "nature")} | '
          f'niveles: {niveles} {levels} | ε = {epsilon}')

    render = dict(render_mode='human', render_fps=fps) if ventana else {}
    environment = gym.make('Procgen-v0', **config['env'], **levels, **render)
    agent = DQNAgent(environment=environment, params={**config['agent']['params'], 'seed': seed})
    agent.read_model(run_dir / 'models' / f'dqn_seed{seed}.pt')
    print('Testing mode!')
    results_test = agent.test(total_episodes=total_episodes, seed=seed, epsilon=epsilon)
    environment.close()

    for r in results_test[:10]:   # los 10 primeros
        fin = 'llega al queso' if r['success'] else 'se acaba el tiempo'
        print(f"episodio {r['episode']}: nivel {r['level_seed']} | pasos {r['steps']} | {fin}")
    s = summarize(results_test)
    print(f"éxito {s['success_rate']:.0%} | pasos medios {s['mean_steps']:.0f} | "
          f"pasos en los éxitos {s['mean_steps_success']:.0f} ({len(results_test)} episodios)")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default=None, help='carpeta de la ejecución (por defecto, la última de IMPALA)')
    parser.add_argument('--niveles', choices=['train', 'test'], default='train')
    parser.add_argument('--episodios', type=int, default=3)
    parser.add_argument('--fps', type=int, default=8, help='pasos por segundo en la ventana')
    parser.add_argument('--epsilon', type=float, default=0.0, help='acciones al azar (0 = voraz)')
    parser.add_argument('--sin-ventana', action='store_true', help='sin ventana: solo números')
    parser.add_argument('--experimento', default='dqn_impala_nivel5', help='carpeta dentro de results/')
    args = parser.parse_args()
    run_dir = args.run or last_run(args.experimento)
    test_dqn(run_dir, args.niveles, args.episodios, args.fps,
             epsilon=args.epsilon, ventana=not args.sin_ventana)
