"""Procgen con la API de Gymnasium.

Procgen (Cobbe et al., 2020) solo ofrece la API antigua de gym (reset sin seed,
step con 4 valores y un reset que no reinicia). Esta clase habla directamente con
el motor de Procgen (ProcgenGym3Env, API gym3) y ofrece la API de Gymnasium:

    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(action)

Además:
  * reduce las 15 acciones a 4 movimientos (0 ↑, 1 →, 2 ↓, 3 ←),
  * devuelve la imagen como (3, 64, 64) uint8 (canales primero, como espera Conv2d).
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from gym3 import ViewerWrapper
from procgen import ProcgenGym3Env

# Índices de las 15 acciones de Procgen (procgen/env.py, get_combos):
# 0 ←↓  1 ←  2 ←↑  3 ↓  4 nada  5 ↑  6 →↓  7 →  8 →↑  9–14 teclas D A W S Q E
# Movimientos en el orden ↑ → ↓ ← (el mismo que CliffWalking en el Tema 6)
MOVE_ACTIONS = (5, 7, 3, 1)
N_PROCGEN_ACTIONS = 15
MAX_SEED = 2**31 - 1
OBS_SHAPE = (3, 64, 64)


class ProcgenEnv(gym.Env):
    """Un juego de Procgen con la API de Gymnasium.

    Parámetros
    ----------
    env_name : juego de Procgen ("maze", "heist", "chaser", ...).
    num_levels : número de niveles distintos (0 = ilimitados).
    start_level : semilla del primer nivel; los niveles son start_level ... start_level+num_levels-1.
    distribution_mode : "easy" o "hard".
    action_set : "moves" (4 movimientos) o "full" (las 15 acciones originales).
    render_mode : None, "rgb_array" (imagen de 512 x 512) o "human" (ventana en
        pantalla, como render_mode="human" en las prácticas; teclas: P pausa,
        S paso a paso con la pausa, F rápido, O oculta la ayuda).
    render_fps : pasos por segundo en la ventana (solo con "human").
    **procgen_kwargs : otras opciones de Procgen (use_backgrounds, restrict_themes, ...).
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 15}

    def __init__(self, env_name="maze", num_levels=0, start_level=0,
                 distribution_mode="easy", action_set="moves", render_mode=None,
                 render_fps=15, **procgen_kwargs):
        if num_levels < 0:
            raise ValueError("num_levels debe ser >= 0 (0 = ilimitados)")
        if start_level < 0:
            raise ValueError("start_level debe ser >= 0")
        if action_set not in ("moves", "full"):
            raise ValueError('action_set debe ser "moves" o "full"')
        if render_mode not in (None, "rgb_array", "human"):
            raise ValueError('render_mode debe ser None, "rgb_array" o "human"')

        self.env_name = env_name
        self.num_levels = num_levels
        self.start_level = start_level
        self.distribution_mode = distribution_mode
        self.action_set = action_set
        self.render_mode = render_mode
        self.render_fps = render_fps
        self.procgen_kwargs = procgen_kwargs

        if action_set == "moves":
            self._action_map = MOVE_ACTIONS
        else:
            self._action_map = tuple(range(N_PROCGEN_ACTIONS))
        self.action_space = spaces.Discrete(len(self._action_map))
        self.observation_space = spaces.Box(0, 255, OBS_SHAPE, dtype=np.uint8)

        self._procgen = None      # motor de Procgen (se crea en reset)
        self._viewer = None       # ventana de gym3 (solo con render_mode="human")
        self._env = None          # el que se usa: el motor o la ventana que lo envuelve
        self._obs = None          # última observación devuelta (3, 64, 64)
        self._pending_obs = None  # primera imagen del nivel siguiente (fin de episodio)
        self._level_seed = None   # semilla del nivel en juego
        self._steps = 0
        self._needs_reset = True

    # ------------------------------------------------------------------ utilidades
    def _make_procgen(self, rand_seed):
        """Crea el motor de Procgen; rand_seed fija qué niveles salen y en qué orden."""
        if self._procgen is not None:
            self._procgen.close()
        kwargs = dict(num=1, env_name=self.env_name, num_levels=self.num_levels,
                      start_level=self.start_level,
                      distribution_mode=self.distribution_mode,
                      rand_seed=int(rand_seed), **self.procgen_kwargs)
        if self.render_mode in ("rgb_array", "human"):
            kwargs["render_mode"] = "rgb_array"  # Procgen pone la imagen grande en info["rgb"]
        self._procgen = ProcgenGym3Env(**kwargs)

        if self.render_mode == "human":
            # Ventana de gym3 (la misma que usa procgen.interactive): dibuja info["rgb"]
            # en cada act() y espera lo necesario para ir a render_fps pasos por segundo.
            # Se crea una sola vez; al recrear el motor solo se le cambia el entorno.
            if self._viewer is None:
                self._viewer = ViewerWrapper(self._procgen, info_key="rgb", tps=self.render_fps)
            else:
                self._viewer.env = self._procgen
            self._env = self._viewer
        else:
            self._env = self._procgen

    def _observe(self):
        """Devuelve (recompensa, imagen (3,64,64), first, info) del motor."""
        rew, ob, first = self._env.observe()
        obs = np.transpose(ob["rgb"][0], (2, 0, 1)).copy()  # (64,64,3) -> (3,64,64)
        info = self._env.get_info()[0]
        return float(rew[0]), obs, bool(first[0]), info

    def _get_info(self):
        return {"level_seed": self._level_seed, "steps": self._steps}

    # ----------------------------------------------------------------- API Gymnasium
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)  # inicializa self.np_random con la semilla

        # Si hay semilla, el motor no existe o el episodio está a medias, se crea de
        # nuevo (el motor de Procgen no sabe reiniciar un episodio en curso).
        # Si el episodio acaba de terminar, Procgen ya ha generado el nivel siguiente.
        if seed is not None or self._env is None or self._pending_obs is None:
            self._make_procgen(self.np_random.integers(MAX_SEED))
            _, self._obs, _, info = self._observe()
        else:
            self._obs = self._pending_obs
            info = self._env.get_info()[0]

        self._level_seed = int(info["level_seed"])
        self._pending_obs = None
        self._steps = 0
        self._needs_reset = False
        return self._obs.copy(), self._get_info()

    def step(self, action):
        if self._needs_reset:
            raise RuntimeError("Llama a reset() antes de step() (o tras terminar el episodio)")
        if not self.action_space.contains(action):
            raise ValueError(f"Acción {action!r} fuera de {self.action_space}")

        self._env.act(np.array([self._action_map[int(action)]]))
        reward, obs, first, info = self._observe()
        self._steps += 1

        terminated = truncated = False
        if first:
            # Fin del episodio: Procgen ya ha pasado al nivel siguiente y 'obs' es su
            # primera imagen. La guardamos para reset() y devolvemos la última imagen
            # del nivel jugado (como hace gym3.ToGymEnv).
            self._pending_obs = obs
            obs = self._obs
            # En maze el episodio solo acaba al llegar al queso (nivel completado)
            # o al agotar el tiempo (500 pasos) -> terminated / truncated.
            terminated = bool(info["prev_level_complete"])
            truncated = not terminated
            self._needs_reset = True

        self._obs = obs
        return obs.copy(), reward, terminated, truncated, self._get_info()

    def render(self):
        if self.render_mode == "rgb_array":
            return self._env.get_info()[0]["rgb"]  # imagen grande, 512 x 512 x 3
        return None  # con "human" la ventana se actualiza sola en cada step

    def close(self):
        if self._procgen is not None:
            self._procgen.close()
            self._procgen = None
        if self._viewer is not None:
            renderer = self._viewer._renderer  # gym3 no ofrece un close() para la ventana
            if renderer.is_open:
                renderer._glfw.destroy_window(renderer._window)
                renderer.is_open = False
            self._viewer = None
        self._env = None