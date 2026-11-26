"""Probar el entorno a mano antes de programar el agente.

Uso (desde la raíz del proyecto):
    python -m scripts.probar_entorno                  # 5 episodios aleatorios + GIF
    python -m scripts.probar_entorno --episodios 10 --num-levels 1 --start-level 7
    python -m scripts.probar_entorno --juego heist
    python -m scripts.probar_entorno --ver            # verlo en una ventana
    python -m scripts.probar_entorno --ver --fps 5    # más despacio

Con --ver se abre una ventana (como render_mode="human" en las prácticas).
Teclas en la ventana: P pausa, S avanza un paso con la pausa puesta, F modo rápido,
O oculta la ayuda. Cerrar la ventana no para el script: espera a que acabe.

Muestra por consola qué devuelve el entorno en reset y step, juega episodios con
acciones al azar y guarda un GIF del primero en results/gifs/.
"""
import argparse
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")  # avisos de gym antiguo

import imageio
import numpy as np

from envs.procgen_wrapper import ProcgenEnv

GIF_DIR = Path(__file__).resolve().parents[1] / "results" / "gifs"
NOMBRES = ["↑", "→", "↓", "←"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--juego", default="maze")
    parser.add_argument("--episodios", type=int, default=5)
    parser.add_argument("--num-levels", type=int, default=0)
    parser.add_argument("--start-level", type=int, default=0)
    parser.add_argument("--semilla", type=int, default=0)
    parser.add_argument("--ver", action="store_true", help="mostrar en una ventana")
    parser.add_argument("--fps", type=int, default=15, help="pasos por segundo con --ver")
    args = parser.parse_args()

    env = ProcgenEnv(env_name=args.juego, num_levels=args.num_levels,
                     start_level=args.start_level, distribution_mode="easy",
                     render_mode="human" if args.ver else "rgb_array",
                     render_fps=args.fps)
    guardar_gif = not args.ver
    rng = np.random.default_rng(args.semilla)

    # 1) Qué devuelve el entorno
    print("observation_space:", env.observation_space)
    print("action_space:     ", env.action_space, "->", NOMBRES)
    obs, info = env.reset(seed=args.semilla)
    print("reset -> obs", obs.shape, obs.dtype, "valores", obs.min(), "-", obs.max(), "| info", info)
    obs, r, terminated, truncated, info = env.step(1)
    print(f"step(→) -> r={r}, terminated={terminated}, truncated={truncated}, info={info}\n")

    # 2) Episodios con acciones al azar
    frames = []
    exitos, pasos_totales = 0, []
    for ep in range(args.episodios):
        obs, info = env.reset(seed=args.semilla + ep) if ep == 0 else env.reset()
        nivel = info["level_seed"]
        retorno = 0.0
        if ep == 0 and guardar_gif:
            frames.append(env.render())
        while True:
            obs, r, terminated, truncated, info = env.step(int(rng.integers(4)))
            retorno += r
            if ep == 0 and guardar_gif:
                frames.append(env.render())
            if terminated or truncated:
                break
        fin = "llega al queso" if terminated else "se acaba el tiempo"
        print(f"episodio {ep}: nivel {nivel:>10} | pasos {info['steps']:>3} | "
              f"retorno {retorno:4.1f} | {fin}")
        exitos += terminated
        pasos_totales.append(info["steps"])

    print(f"\néxito {exitos}/{args.episodios} | pasos medios {np.mean(pasos_totales):.0f}")

    # 3) GIF del primer episodio: imagen de 512x512 reducida a 256x256 y uno de
    #    cada dos fotogramas, para que el archivo no pese decenas de MB
    if guardar_gif:
        GIF_DIR.mkdir(parents=True, exist_ok=True)
        gif = GIF_DIR / f"probar_{args.juego}.gif"
        imageio.mimsave(gif, [f[::2, ::2] for f in frames[::2]], duration=1 / 15)
        print("GIF guardado en", gif)
    env.close()


if __name__ == "__main__":
    main()