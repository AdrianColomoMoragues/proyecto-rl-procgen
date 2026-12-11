"""
    Ver jugar al agente PPO entrenado (como maze_dqn_test.py y lunar_lander_test.py).
    Carga el modelo de una ejecución de maze_ppo_train.py y juega en una ventana.

    Uso:  python maze_ppo_test.py                                   (última ejecución de ppo_nivel5)
          python maze_ppo_test.py --experimento ppo_10niveles --episodios 10
          python maze_ppo_test.py --niveles test                    (laberintos que no ha visto)
          python maze_ppo_test.py --greedy                          (la acción más probable, sin sortear)
          python maze_ppo_test.py --sin-ventana --episodios 100     (solo números, rápido)
          python maze_ppo_test.py --semilla 2                       (modelo de otra semilla: ppo_seed2.pt)
"""
import argparse
import json
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')  # avisos del gym antiguo

import gymnasium as gym

import envs  # registra Procgen-v0
from agents.ppo_agent import PPOAgent
from utils.evaluation import summarize


def last_run(experiment):
    """Carpeta más reciente de results/<experiment>/ que tenga modelo entrenado."""
    runs = sorted(Path('results', experiment).glob('*/models/ppo_seed*.pt'))
    if not runs:
        raise FileNotFoundError(f'No hay modelos en results/{experiment}/')
    return runs[-1].parents[1]


def test_ppo(run_dir, niveles='train', total_episodes=3, fps=8, seed=0, greedy=False, ventana=True):
    run_dir = Path(run_dir)
    config = json.loads((run_dir / 'config.json').read_text(encoding='utf-8'))['config']
    levels = config['eval']['train_levels'] if niveles == 'train' else config['eval']['test_levels']
    print(f'Ejecución: {run_dir} | niveles: {niveles} {levels} | '
          f'política: {"la más probable" if greedy else "sortear con π"}')

    render = dict(render_mode='human', render_fps=fps) if ventana else {}
    environment = gym.make('Procgen-v0', **config['env'], **levels, **render)
    agent = PPOAgent(environment=environment, params={**config['agent']['params'], 'seed': seed})
    agent.read_model(run_dir / 'models' / f'ppo_seed{seed}.pt')
    print('Testing mode!')
    results_test = agent.test(total_episodes=total_episodes, seed=seed, deterministic=greedy)
    environment.close()

    for r in results_test[:10]:   # los 10 primeros
        fin = 'llega al queso' if r['success'] else 'se acaba el tiempo'
        print(f"episodio {r['episode']}: nivel {r['level_seed']} | pasos {r['steps']} | {fin}")
    s = summarize(results_test)
    print(f"éxito {s['success_rate']:.0%} | pasos medios {s['mean_steps']:.0f} | "
          f"pasos en los éxitos {s['mean_steps_success']:.0f} ({len(results_test)} episodios)")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default=None, help='carpeta de la ejecución (por defecto, la última)')
    parser.add_argument('--niveles', choices=['train', 'test'], default='train')
    parser.add_argument('--episodios', type=int, default=3)
    parser.add_argument('--fps', type=int, default=8, help='pasos por segundo en la ventana')
    parser.add_argument('--greedy', action='store_true', help='la acción más probable, sin sortear')
    parser.add_argument('--sin-ventana', action='store_true', help='sin ventana: solo números')
    parser.add_argument('--experimento', default='ppo_nivel5', help='carpeta dentro de results/')
    parser.add_argument('--semilla', type=int, default=0, help='qué modelo cargar: models/ppo_seed<semilla>.pt')
    args = parser.parse_args()
    run_dir = args.run or last_run(args.experimento)
    test_ppo(run_dir, args.niveles, args.episodios, args.fps, seed=args.semilla,
             greedy=args.greedy, ventana=not args.sin_ventana)
