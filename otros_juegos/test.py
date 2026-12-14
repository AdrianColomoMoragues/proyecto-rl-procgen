"""
    Ver jugar a un agente PPO entrenado con otros_juegos/train.py (como maze_ppo_test.py).

    Uso (desde la carpeta del proyecto):
        python -m otros_juegos.test --juego coinrun                     (última ejecución, con ventana)
        python -m otros_juegos.test --juego coinrun --niveles test      (niveles que no ha visto)
        python -m otros_juegos.test --juego coinrun --greedy            (acción más probable)
        python -m otros_juegos.test --juego coinrun --sin-ventana --episodios 100
"""
import argparse
import json
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')  # avisos del gym antiguo

import gymnasium as gym
import numpy as np

import envs  # registra Procgen-v0
from agents.ppo_agent import PPOAgent
from utils.evaluation import summarize


def last_run(juego):
    runs = sorted(Path('results', 'otros_juegos', juego).glob('*/models/ppo_seed*.pt'))
    if not runs:
        raise FileNotFoundError(f'No hay modelos en results/otros_juegos/{juego}/')
    return runs[-1].parents[1]


def test_juego(run_dir, niveles='train', total_episodes=3, fps=15, seed=0, greedy=False, ventana=True):
    run_dir = Path(run_dir)
    config = json.loads((run_dir / 'config.json').read_text(encoding='utf-8'))['config']
    levels = config['eval']['train_levels'] if niveles == 'train' else config['eval']['test_levels']
    print(f"Ejecución: {run_dir} | juego: {config['env']['env_name']} | niveles: {niveles} {levels} | "
          f"política: {'la más probable' if greedy else 'sortear con π'}")

    render = dict(render_mode='human', render_fps=fps) if ventana else {}
    environment = gym.make('Procgen-v0', **config['env'], **levels, **render)
    agent = PPOAgent(environment=environment, params={**config['agent']['params'], 'seed': seed})
    agent.read_model(run_dir / 'models' / f'ppo_seed{seed}.pt')
    results = agent.test(total_episodes=total_episodes, seed=seed, deterministic=greedy)
    environment.close()

    for r in results[:10]:
        print(f"episodio {r['episode']}: nivel {r['level_seed']} | pasos {r['steps']} | "
              f"recompensa {r['reward']:.1f} | {'nivel completado' if r['success'] else 'no completado'}")
    s = summarize(results)
    print(f"recompensa media {s['mean_reward']:.2f} | niveles completados {s['success_rate']:.0%} | "
          f"pasos medios {s['mean_steps']:.0f} ({len(results)} episodios)")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--juego', required=True)
    parser.add_argument('--run', default=None, help='carpeta de la ejecución (por defecto, la última)')
    parser.add_argument('--niveles', choices=['train', 'test'], default='train')
    parser.add_argument('--episodios', type=int, default=3)
    parser.add_argument('--fps', type=int, default=15)
    parser.add_argument('--semilla', type=int, default=0)
    parser.add_argument('--greedy', action='store_true')
    parser.add_argument('--sin-ventana', action='store_true')
    args = parser.parse_args()
    test_juego(args.run or last_run(args.juego), args.niveles, args.episodios, args.fps,
               seed=args.semilla, greedy=args.greedy, ventana=not args.sin_ventana)
