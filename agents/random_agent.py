"""
    Agente aleatorio (baseline) para Procgen Maze.
    Se construye con el entorno y un diccionario de parámetros, y tiene un método test(total_episodes).
"""
import time

import gymnasium as gym


class RandomAgent:
    def __init__(self, environment, params={}):
        self.env = environment
        self.action_size = self.env.action_space.n
        # Copia propia del espacio de acciones: sembrarla no toca la del entorno
        self.action_space = gym.spaces.Discrete(self.action_size)
        self.seed = params.get('seed', None)
        self.action_space.seed(self.seed)
        # para guardar resultados
        self.results = []

    def act(self, state):
        """Política aleatoria: ignora el estado y elige una acción al azar (0 ↑, 1 →, 2 ↓, 3 ←)."""
        return int(self.action_space.sample())

    def test(self, total_episodes, save_results=False):
        results_test = []
        for episode in range(total_episodes):
            # La semilla solo en el primer episodio: fija la secuencia de niveles
            state, info = self.env.reset(seed=self.seed if episode == 0 else None)
            level_seed = info['level_seed']
            total_reward = 0
            while True:
                action = self.act(state)
                next_state, reward, terminated, truncated, info = self.env.step(action)
                total_reward += reward          # ANTES del break: así cuenta el +10 del queso
                if self.env.render_mode == 'human':
                    time.sleep(.05)
                if terminated or truncated:
                    break
                state = next_state
            result = {'episode': episode, 'level_seed': level_seed, 'reward': total_reward,
                      'steps': info['steps'], 'success': int(terminated)}
            results_test.append(result)
            if save_results:
                self.results.append(result)
            print(f"Episode {episode:4d} | Total reward: {total_reward:6.1f} | Steps: {info['steps']:3d}", end='\r')
        print()
        return results_test