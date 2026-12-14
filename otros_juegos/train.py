"""
    Entrenar PPO en otros juegos de Procgen (fuera del código principal del proyecto).

    Reutiliza tal cual el agente y el bucle del laberinto: agents/ppo_agent.py,
    envs/procgen_vec_env.py y train_ppo() de maze_ppo_train.py. Lo único que cambia es
    el YAML (otros_juegos/configs/<juego>.yaml): env_name y action_set: full.

    Uso (desde la carpeta del proyecto):
        python -m otros_juegos.train --juego coinrun
        python -m otros_juegos.train --juego coinrun --steps 50000      (prueba corta)
        python -m otros_juegos.train --config otros_juegos/configs/heist.yaml

    Métricas: "éxito" = el juego marca el nivel como completado (llegar a la moneda en
    CoinRun, a la gema en Heist, comerse todos los puntos en Chaser). En juegos de
    puntuación (StarPilot, FruitBot, BigFish...) mira la recompensa media (mean_reward).
"""
import argparse
import json
from pathlib import Path

from maze_ppo_train import train_ppo

CONFIGS = Path(__file__).parent / 'configs'


def last_run(experiment):
    runs = sorted(Path('results', experiment).glob('*/summary.json'))
    return runs[-1].parent if runs else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--juego', default=None, help='nombre del YAML en otros_juegos/configs/')
    parser.add_argument('--config', default=None, help='ruta de un YAML (en lugar de --juego)')
    parser.add_argument('--steps', type=int, default=None, help='sustituye train.total_steps')
    args = parser.parse_args()
    if not args.config and not args.juego:
        parser.error('indica --juego o --config')
    config_file = args.config or CONFIGS / f'{args.juego}.yaml'

    train_ppo(str(config_file), args.steps)

    # train_ppo imprime el éxito; aquí se añade la recompensa media (lo que cuenta en juegos de puntuación)
    from utils.config import load_config
    run_dir = last_run(load_config(config_file)['experiment'])
    if run_dir:
        summary = json.loads((run_dir / 'summary.json').read_text(encoding='utf-8'))
        print('\nRecompensa media por episodio (media ± desviación entre semillas)')
        for key, s in summary.items():
            if isinstance(s, dict) and 'mean_reward' in s:
                r = s['mean_reward']
                print(f"{key:13}: {r['mean']:.2f} ± {r['std']:.2f}")


if __name__ == '__main__':
    main()
