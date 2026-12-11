"""Varios juegos de Procgen a la vez (entornos en paralelo), para PPO.

ProcgenEnv juega UN laberinto con la API de Gymnasium. PPO recoge cada lote con
muchos laberintos a la vez (64 en el paper de Procgen). ProcgenGym3Env ya es
vectorizado (parámetro num): una sola llamada a act() mueve los N juegos, y el
motor (en C++) los ejecuta sin pasar N veces por Python.

    env = ProcgenVecEnv(num_envs=64, num_levels=10)
    obs, info = env.reset(seed=0)                     # obs: (64, 3, 64, 64) uint8
    obs, rewards, terminated, truncated, info = env.step(actions)   # arrays de 64

Diferencias con ProcgenEnv:
  * todo son arrays con una fila por entorno;
  * reinicio automático: cuando un juego termina, Procgen pasa solo al nivel
    siguiente y su fila de obs ya es la PRIMERA imagen del nivel nuevo
    (no hace falta llamar a reset). Es lo que necesita el rollout de PPO;
  * info["level_seed"] y info["steps"] son los del episodio jugado en ese paso:
    si un juego acaba de terminar, su nivel y su duración (para los registros);
  * step_penalty (opcional): se resta a la recompensa en cada paso (diseño de
    recompensas). Con 0,01: queso en 20 pasos -> 9,8; 500 pasos sin queso -> -5.
"""
import numpy as np
from gymnasium import spaces
from procgen import ProcgenGym3Env

from envs.procgen_wrapper import MOVE_ACTIONS, N_PROCGEN_ACTIONS, MAX_SEED, OBS_SHAPE


class ProcgenVecEnv:
    """N juegos de Procgen en paralelo, con reinicio automático.

    Parámetros
    ----------
    num_envs : número de juegos a la vez.
    env_name, num_levels, start_level, distribution_mode, action_set, **procgen_kwargs :
        los mismos que ProcgenEnv.
    step_penalty : cantidad que se resta a la recompensa en cada paso (0 = sin penalización).
    """

    def __init__(self, num_envs=64, env_name="maze", num_levels=0, start_level=0,
                 distribution_mode="easy", action_set="moves", step_penalty=0.0, **procgen_kwargs):
        if num_envs < 1:
            raise ValueError("num_envs debe ser >= 1")
        if num_levels < 0:
            raise ValueError("num_levels debe ser >= 0 (0 = ilimitados)")
        if start_level < 0:
            raise ValueError("start_level debe ser >= 0")
        if action_set not in ("moves", "full"):
            raise ValueError('action_set debe ser "moves" o "full"')
        if step_penalty < 0:
            raise ValueError("step_penalty debe ser >= 0 (es lo que se RESTA en cada paso)")

        self.num_envs = num_envs
        self.env_name = env_name
        self.num_levels = num_levels
        self.start_level = start_level
        self.distribution_mode = distribution_mode
        self.action_set = action_set
        self.step_penalty = float(step_penalty)
        self.procgen_kwargs = procgen_kwargs

        if action_set == "moves":
            self._action_map = np.array(MOVE_ACTIONS)
        else:
            self._action_map = np.arange(N_PROCGEN_ACTIONS)
        # Espacios de UN juego (como en ProcgenEnv); los arrays tienen num_envs filas
        self.action_space = spaces.Discrete(len(self._action_map))
        self.observation_space = spaces.Box(0, 255, OBS_SHAPE, dtype=np.uint8)

        self._env = None                                       # motor de Procgen
        self._level_seeds = np.zeros(num_envs, dtype=np.int64)  # nivel en juego de cada entorno
        self._steps = np.zeros(num_envs, dtype=np.int64)        # pasos del episodio en curso

    # ------------------------------------------------------------------ utilidades
    def _observe(self):
        """Devuelve (recompensas, imágenes (N,3,64,64), first, lista de infos) del motor."""
        rew, ob, first = self._env.observe()
        obs = np.transpose(ob["rgb"], (0, 3, 1, 2)).copy()  # (N,64,64,3) -> (N,3,64,64)
        return rew.astype(np.float32), obs, first.astype(bool), self._env.get_info()

    # ----------------------------------------------------------------------- API
    def reset(self, seed=None):
        """Crea el motor de nuevo: todos los juegos empiezan un nivel desde el principio.

        Con la misma seed salen los mismos niveles en el mismo orden.
        """
        rng = np.random.default_rng(seed)
        if self._env is not None:
            self._env.close()
        self._env = ProcgenGym3Env(num=self.num_envs, env_name=self.env_name,
                                   num_levels=self.num_levels, start_level=self.start_level,
                                   distribution_mode=self.distribution_mode,
                                   rand_seed=int(rng.integers(MAX_SEED)), **self.procgen_kwargs)
        _, obs, _, infos = self._observe()
        self._level_seeds = np.array([i["level_seed"] for i in infos], dtype=np.int64)
        self._steps[:] = 0
        return obs, {"level_seed": self._level_seeds.copy(), "steps": self._steps.copy()}

    def step(self, actions):
        """Un paso en los N juegos. actions: array de N acciones (0 ↑, 1 →, 2 ↓, 3 ←)."""
        if self._env is None:
            raise RuntimeError("Llama a reset() antes de step()")
        actions = np.asarray(actions, dtype=np.int64)
        if actions.shape != (self.num_envs,):
            raise ValueError(f"Hacen falta {self.num_envs} acciones; llegan {actions.shape}")
        if actions.min() < 0 or actions.max() >= self.action_space.n:
            raise ValueError(f"Acciones fuera de {self.action_space}")

        self._env.act(self._action_map[actions])
        rewards, obs, first, infos = self._observe()
        rewards = rewards - self.step_penalty       # penalización por paso (0 por defecto)
        self._steps += 1

        # Lo que se devuelve en info es del episodio que se ha jugado en ESTE paso
        level_seed = self._level_seeds.copy()
        steps = self._steps.copy()

        # first[i] = el juego i acaba de terminar y ya está en el nivel siguiente.
        # En maze: queso -> terminated; 500 pasos sin llegar -> truncated.
        complete = np.array([i["prev_level_complete"] for i in infos], dtype=bool)
        terminated = first & complete
        truncated = first & ~complete

        # Los juegos que han terminado empiezan a contar en su nivel nuevo
        self._level_seeds[first] = [infos[i]["level_seed"] for i in np.flatnonzero(first)]
        self._steps[first] = 0

        return obs, rewards, terminated, truncated, {"level_seed": level_seed, "steps": steps}

    def close(self):
        if self._env is not None:
            self._env.close()
            self._env = None
